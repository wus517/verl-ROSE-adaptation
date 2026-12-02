"""Exercise the staged ROSE worker, agent, and client with controlled engine outputs."""

import asyncio
from types import SimpleNamespace

import pytest

from verl.experimental.rose import rose_agent_loop_tq
from verl.experimental.rose.rose_agent_loop import RoseAgentLoop
from verl.experimental.rose.rose_agent_loop_tq import RoseAgentLoopWorkerTQBase
from verl.workers.config import RoseRolloutConfig
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.logprobs import pack_rose_checkpoint
from verl.workers.rollout.replica import TokenOutput


def _output(ids, *, version=3):
    return TokenOutput(
        token_ids=ids, log_probs=[-0.1] * len(ids), stop_reason="completed", extra_fields={"global_steps": version}
    )


async def _as_object_ref(result):
    return result


def _chunk(ids, values, start, end):
    logprobs = [
        {
            token: SimpleNamespace(rank=1, logprob=-0.1),
            token + 1000: SimpleNamespace(rank=2, logprob=score),
        }
        for token, score in zip(ids, values, strict=True)
    ]
    return _as_object_ref(pack_rose_checkpoint(ids, logprobs, 2, start, end))


def _worker(monkeypatch, stream, final, *, n=8, **counts):
    server = SimpleNamespace(
        generate_with_checkpoints=SimpleNamespace(remote=stream), generate=SimpleNamespace(remote=final)
    )
    statuses, results, released = [], {}, []

    async def acquire(request_id, **kwargs):
        return "replica", server

    async def put(*, key, partition_id, tag):
        statuses.append(tag["status"])

    async def build_prompt(raw_prompt):
        return [999]

    async def postprocess(output, validate, **kwargs):
        results[kwargs["session_id"]] = output

    monkeypatch.setattr(rose_agent_loop_tq.tq, "async_kv_put", put)
    rollout = SimpleNamespace(n=n, response_length=9, full_determinism=True, name="vllm")
    client = LLMServerClient(SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout)))
    client._acquire_server = acquire
    client._release_server = lambda server_id, request_id: released.append(request_id)
    agent = RoseAgentLoop.__new__(RoseAgentLoop)
    agent.server_manager = client
    agent.rollout_config = rollout
    agent.build_prompt = build_prompt
    worker = RoseAgentLoopWorkerTQBase.__new__(RoseAgentLoopWorkerTQBase)
    worker.rollout_config = rollout
    worker.rose_config = RoseRolloutConfig(staged_branching=True, stage1_tokens=3, stage2_tokens=6, top_k=2, **counts)
    worker._scorer_lock = asyncio.Lock()
    worker._make_agent_loop = lambda: agent
    worker._agent_loop_postprocess = postprocess
    worker.semantic_scorer = SimpleNamespace(score=lambda _, log_probs, valid: log_probs[:, 1].copy())
    return worker, statuses, results, released


async def _sample(worker):
    await worker._run_prompt({"uid": "q", "raw_prompt": []}, {}, {"validate": False, "step": 4})


def test_stages_use_frozen_prefixes_and_launch_children_while_parents_are_running(monkeypatch):
    async def run():
        fast_root_passed_stage2 = asyncio.Event()
        all_children_started = asyncio.Event()
        requests, finished = {}, []
        # Leaves 3 and 4 inherit one token. Leaf 3 happens to reproduce root 0's first three tokens.
        generated = {
            0: ([11, 12, 13, 14, 15, 16, 17], [0, 10, 0, 85, 99, 0, 1000]),
            1: ([21, 22], [0, 9]),  # early stop before both checkpoints
            2: ([31, 32, 33, 34], [0, 0, 0, 0]),
            3: ([12, 13, 44, 45, 46], [100, 0, 90, 0, 0]),
            4: ([52, 53, 54, 55, 56], [100, 80, 0, 0, 0]),
        }
        expected_input = {0: [], 1: [], 2: [], 3: [11], 4: [21], 5: [11, 12, 13, 14], 6: [11, 12, 13], 7: [21, 52]}

        async def stream(*, request_id, prompt_ids, checkpoints, sampling_params, **kwargs):
            index = int(request_id.rsplit("-", 1)[1])
            requests[index] = prompt_ids[1:]
            assert checkpoints == ((3, 6) if index < 3 else (5,))
            assert sampling_params == {"logprobs": 2, "max_tokens": 9 - len(requests[index])}
            if index != 0:
                await fast_root_passed_stage2.wait()
            ids, scores = generated[index]
            start = 0
            for checkpoint in checkpoints:
                end = min(checkpoint, len(ids))
                if end > start:
                    yield _chunk(ids, scores, start, end)
                    start = end
            if index == 0:
                fast_root_passed_stage2.set()
                await all_children_started.wait()
            finished.append(index)
            yield _as_object_ref(_output(ids))

        async def final(*, request_id, prompt_ids, sampling_params, **kwargs):
            index = int(request_id.rsplit("-", 1)[1])
            requests[index] = prompt_ids[1:]
            assert 0 not in finished
            assert sampling_params == {"logprobs": 0, "max_tokens": 9 - len(requests[index])}
            if len(requests) == 8:
                all_children_started.set()
            return _output([index + 100])

        worker, statuses, results, released = _worker(
            monkeypatch, stream, final, root_trajectories=3, stage1_branch_count=2, stage2_branch_count=3
        )
        await asyncio.wait_for(_sample(worker), timeout=3)
        assert statuses == ["running", "finished"]
        assert requests == expected_input
        assert sorted(released) == [f"rose-q-{i}" for i in range(8)]
        assert sorted(results) == list(range(8))
        expected_parents = [None, None, None, 0, 1, 0, 3, 4]
        for index, output in results.items():
            continuation = generated[index][0] if index in generated else [index + 100]
            assert output.response_ids == [*expected_input[index], *continuation]
            assert output.response_logprobs == [-0.1] * len(output.response_ids)
            metadata = output.extra_fields["rose_tree_metadata"]
            assert metadata["parent_trajectory_id"] == expected_parents[index]
            assert metadata["branch_pos"] == len(expected_input[index])
            assert metadata["path_ends"][-1] == len(output.response_ids)
        for stage in (1, 2):
            assert results[0].extra_fields[f"rose_stage{stage}_wait_seconds"] >= 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("n", "counts", "expected_checkpoints"),
    [
        (8, {}, [(3, 6)] * 4 + [(6,)] * 2 + [()] * 2),
        (
            6,
            {"root_trajectories": 2, "stage1_branch_count": 3, "stage2_branch_count": 1},
            [(3, 6)] * 2 + [(6,)] * 3 + [()],
        ),
        (4, {"root_trajectories": 2, "stage1_branch_count": 0}, [(6,)] * 2 + [()] * 2),
        (3, {"root_trajectories": 2, "stage1_branch_count": 1, "stage2_branch_count": 0}, [(3,)] * 2 + [()]),
        (2, {"root_trajectories": 2, "stage1_branch_count": 0, "stage2_branch_count": 0}, [()] * 2),
    ],
)
def test_staged_counts_with_early_ends_and_root_fallbacks(monkeypatch, n, counts, expected_checkpoints):
    requested = {}

    async def stream(*, request_id, prompt_ids, checkpoints, **kwargs):
        assert prompt_ids == [999]
        index = int(request_id.rsplit("-", 1)[1])
        requested[index] = checkpoints
        ids = [index + 10]
        yield _chunk(ids, [float("nan")], 0, 1)
        yield _as_object_ref(_output(ids))

    async def final(*, request_id, prompt_ids, **kwargs):
        assert prompt_ids == [999]
        requested[int(request_id.rsplit("-", 1)[1])] = ()
        return _output([200])

    worker, statuses, results, _ = _worker(monkeypatch, stream, final, n=n, **counts)
    asyncio.run(asyncio.wait_for(_sample(worker), timeout=3))
    assert statuses == ["running", "finished"]
    assert len(results) == n
    assert [requested[index] for index in range(n)] == expected_checkpoints
    assert all(output.extra_fields["rose_tree_metadata"]["root_restart"] for output in results.values())


@pytest.mark.parametrize("cancel", [False, True])
def test_failure_drains_siblings_before_publishing_terminal_status(monkeypatch, cancel):
    async def run():
        failing = asyncio.Event()
        release = asyncio.Event()

        async def stream(*, request_id, **kwargs):
            if request_id.endswith("-0"):
                failing.set()
                if not cancel:
                    raise RuntimeError("engine failed")
            await release.wait()
            yield _chunk([2], [0.4], 0, 1)
            yield _as_object_ref(_output([2]))

        async def final(**kwargs):
            raise AssertionError("should not reach stage two")

        worker, statuses, results, released = _worker(monkeypatch, stream, final)
        task = asyncio.create_task(_sample(worker))
        await failing.wait()
        if cancel:
            task.cancel()
        await asyncio.sleep(0)
        assert statuses == ["running"]
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        assert statuses == ["running", "failure"]
        assert not results
        assert sorted(released) == [f"rose-q-{i}" for i in range(4)]

    asyncio.run(asyncio.wait_for(run(), timeout=3))
