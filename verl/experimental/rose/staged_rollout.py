import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.rose.rose_agent_loop import RoseAgentLoop
from verl.experimental.rose.semantic_entropy import SemanticEntropyScorer
from verl.workers.rollout.logprobs import RoseCheckpoint


@dataclass
class Trajectory:
    output: AgentLoopOutput
    semantic_entropy: np.ndarray
    parent_trajectory_id: int | None
    branch_pos: int
    root_restart: bool


@dataclass(frozen=True)
class _Snapshot:
    ids: list[int]
    log_probs: list[float]
    scores: list[float]


def _select_pivots(
    snapshots: list[_Snapshot], count: int, used_prefixes: set[tuple[int, ...]]
) -> list[tuple[int, int]]:
    # Compare scores first, then preserve ROSE's trajectory and position order on ties.
    ranked = sorted(
        (-score, parent_id, pos)
        for parent_id, snapshot in enumerate(snapshots)
        for pos, score in enumerate(snapshot.scores)
        if math.isfinite(score)
    )
    selected = []
    for _, parent_id, pos in ranked:
        prefix = tuple(snapshots[parent_id].ids[:pos])
        if prefix in used_prefixes:
            continue
        used_prefixes.add(prefix)
        selected.append((parent_id, pos))
        if len(selected) == count:
            break
    return selected


@dataclass
class _StagedLeaf:
    task: asyncio.Task[Trajectory]
    checkpoints: dict[int, asyncio.Future[_Snapshot | None]]

    async def snapshot(self, length: int) -> _Snapshot:
        snapshot = await self.checkpoints[length]
        if snapshot is None:
            self.task.result()
            raise RuntimeError(f"ROSE request ended without a snapshot for checkpoint {length}")
        return snapshot


async def sample_staged_trajectories(
    agent_loop: RoseAgentLoop,
    scorer: SemanticEntropyScorer,
    scorer_lock: asyncio.Lock,
    *,
    uid: str,
    prompt_ids: list[int],
    sampling_params: dict[str, Any],
    priority: int,
    root_trajectories: int,
    stage1_branch_count: int,
    stage2_branch_count: int,
    s1: int,
    s2: int,
) -> list[Trajectory]:
    leaves: list[_StagedLeaf] = []
    used_prefixes: set[tuple[int, ...]] = set()
    loop = asyncio.get_running_loop()

    def start_leaf(checkpoints: tuple[int, ...], parent_id: int | None = None, prefix: _Snapshot | None = None) -> None:
        trajectory_id = len(leaves)
        prefix = prefix if prefix is not None else _Snapshot([], [], [])
        branch_pos = len(prefix.ids)
        ready = {length: loop.create_future() for length in checkpoints}

        async def generate() -> Trajectory:
            ids = prefix.ids.copy()
            log_probs = prefix.log_probs.copy()
            scores = prefix.scores.copy()
            score_seconds = 0.0
            payload_bytes = 0

            def publish_snapshots(*, finished: bool = False) -> None:
                for length, future in ready.items():
                    if not future.done() and (finished or len(ids) >= length):
                        future.set_result(_Snapshot(ids[:length], log_probs[:length], scores[:length]))

            async def on_checkpoint(chunk: RoseCheckpoint) -> None:
                nonlocal score_seconds, payload_bytes
                if chunk.start != len(ids) - branch_pos:
                    raise RuntimeError(f"Non-contiguous ROSE checkpoint for trajectory {trajectory_id}")
                topk = (chunk.topk_token_ids, chunk.topk_logprobs, chunk.topk_valid_mask)
                async with scorer_lock:
                    started = time.perf_counter()
                    chunk_scores = await asyncio.to_thread(scorer.score, *topk)
                    score_seconds += time.perf_counter() - started
                chunk_scores[chunk.topk_valid_mask.sum(axis=1) < 2] = -np.inf
                ids.extend(chunk.token_ids)
                log_probs.extend(chunk.log_probs)
                scores.extend(chunk_scores.tolist())
                payload_bytes += sum(array.nbytes for array in topk)
                publish_snapshots()

            output = await agent_loop.generate_staged(
                request_id=f"rose-{uid}-{trajectory_id}",
                prompt_ids=prompt_ids,
                prefix_ids=prefix.ids,
                prefix_logprobs=prefix.log_probs,
                sampling_params=sampling_params,
                priority=priority,
                checkpoints=checkpoints,
                on_checkpoint=on_checkpoint,
            )
            if checkpoints:
                expected = min(checkpoints[-1], len(output.response_ids))
                if ids != output.response_ids[:expected] or log_probs != output.response_logprobs[:expected]:
                    raise RuntimeError(f"Incomplete or inconsistent ROSE checkpoints for trajectory {trajectory_id}")
                publish_snapshots(finished=True)

            semantic_entropy = np.asarray(scores, dtype=np.float32)
            finite_entropy = semantic_entropy[np.isfinite(semantic_entropy)]
            output.extra_fields.update(
                rose_semantic_score_seconds=score_seconds,
                rose_semantic_scored_tokens=len(scores) - branch_pos,
                rose_generation_seconds=float(output.metrics.generate_sequences),
                rose_prefix_reuse_tokens=branch_pos,
                rose_new_generated_tokens=len(output.response_ids) - branch_pos,
                rose_root_restart=parent_id is None,
                rose_branch_pos=branch_pos,
                rose_semantic_entropy_max=float(finite_entropy.max()) if finite_entropy.size else None,
                rose_topk_payload_bytes=payload_bytes,
            )
            return Trajectory(output, semantic_entropy, parent_id, branch_pos, parent_id is None)

        def unblock_on_failure(_: asyncio.Task[Trajectory]) -> None:
            for future in ready.values():
                if not future.done():
                    future.set_result(None)

        task = asyncio.create_task(generate())
        task.add_done_callback(unblock_on_failure)
        leaves.append(_StagedLeaf(task, ready))

    async def expand(length: int, count: int, next_checkpoints: tuple[int, ...]) -> None:
        snapshots = await asyncio.gather(*(leaf.snapshot(length) for leaf in leaves))
        for leaf in leaves:
            if leaf.task.done():
                leaf.task.result()
        for parent_id, pos in _select_pivots(snapshots, count, used_prefixes):
            parent = snapshots[parent_id]
            start_leaf(
                next_checkpoints, parent_id, _Snapshot(parent.ids[:pos], parent.log_probs[:pos], parent.scores[:pos])
            )
        target = len(snapshots) + count
        while len(leaves) < target:
            start_leaf(next_checkpoints)

    try:
        stages = [(length, count) for length, count in ((s1, stage1_branch_count), (s2, stage2_branch_count)) if count]
        for _ in range(root_trajectories):
            start_leaf(tuple(length for length, _ in stages))
        waits = {}
        for index, (length, count) in enumerate(stages):
            stage_started = time.perf_counter()
            await expand(length, count, tuple(later_length for later_length, _ in stages[index + 1 :]))
            stage_number = 1 if length == s1 else 2
            waits[f"rose_stage{stage_number}_wait_seconds"] = time.perf_counter() - stage_started
        await asyncio.wait([leaf.task for leaf in leaves])
        trajectories = [leaf.task.result() for leaf in leaves]
        trajectories[0].output.extra_fields.update(waits)
        return trajectories
    except (Exception, asyncio.CancelledError):
        # Do not cancel Ray RPCs whose engine requests may still be running.
        pending = asyncio.gather(*(leaf.task for leaf in leaves), return_exceptions=True)
        cancellation = None
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError as error:
                cancellation = error
        if cancellation is not None:
            raise cancellation from None
        raise
