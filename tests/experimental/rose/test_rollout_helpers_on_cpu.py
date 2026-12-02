"""CPU-only tests for ROSE rollout control-flow helpers."""

import asyncio
import random
from types import SimpleNamespace

import numpy as np
import pytest

from verl.experimental.rose import rose_agent_loop_tq
from verl.experimental.rose.rose_agent_loop import RoseAgentLoop
from verl.experimental.rose.rose_agent_loop_tq import (
    RoseAgentLoopWorkerTQBase,
    _plan_root_restarts,
    _select_branch,
    _Trajectory,
    _validate_policy_versions,
)
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ, AgentLoopWorkerTQBase
from verl.trainer.ppo.v1.trainer_base import _compute_rose_rollout_metrics, _extract_advantage_extra_fields
from verl.workers.rollout.logprobs import (
    ROSE_TOPK_LOGPROBS_FIELD,
    ROSE_TOPK_TOKEN_IDS_FIELD,
    ROSE_TOPK_VALID_MASK_FIELD,
)


def _trajectory(scores, *, global_steps=3, min_global_steps=3, max_global_steps=3):
    output = SimpleNamespace(
        extra_fields={
            "global_steps": global_steps,
            "min_global_steps": min_global_steps,
            "max_global_steps": max_global_steps,
        }
    )
    return _Trajectory(output, np.asarray(scores, dtype=np.float32), None, 0, True)


def test_select_branch_uses_global_maximum_and_stable_tie_break():
    trajectories = [_trajectory([0.1, 0.8]), _trajectory([0.8, 0.2])]

    assert _select_branch(trajectories) == (0, 1)


def test_select_branch_returns_none_without_finite_score():
    assert _select_branch([_trajectory([np.nan, -np.inf])]) is None


@pytest.mark.parametrize("epsilon", [0.0, 0.5, 1.0])
def test_plan_root_restarts_preserves_epsilon_draws(epsilon):
    rng = random.Random(3)
    original_rng = random.Random(3)
    expected = [index == 0 or original_rng.random() < epsilon for index in range(8)]

    assert _plan_root_restarts(8, rng, epsilon) == expected
    assert rng.getstate() == original_rng.getstate()


def test_validate_policy_versions_accepts_one_atomic_version():
    _validate_policy_versions([_trajectory([0.1]), _trajectory([0.2])], expected_version=3)


@pytest.mark.parametrize(
    ("trajectories", "expected_version", "message"),
    [
        ([_trajectory([0.1], min_global_steps=2, max_global_steps=3)], 3, "spans policy versions"),
        ([_trajectory([0.1], global_steps=2, min_global_steps=3, max_global_steps=3)], 3, "inconsistent"),
        ([_trajectory([0.1], global_steps=2, min_global_steps=2, max_global_steps=2)], 3, "expected policy version"),
    ],
)
def test_validate_policy_versions_fails_closed(trajectories, expected_version, message):
    with pytest.raises(RuntimeError, match=message):
        _validate_policy_versions(trajectories, expected_version)


def test_tq_worker_base_remains_public_and_extensible():
    assert hasattr(AgentLoopWorkerTQ, "remote")
    assert issubclass(RoseAgentLoopWorkerTQBase, AgentLoopWorkerTQBase)


def _mock_rollout_worker(monkeypatch, generate, *, prefetch_limit, epsilon=0.5):
    statuses, records = [], []

    async def put(*, key, partition_id, tag):
        statuses.append((key, tag["status"]))

    async def build_prompt(raw_prompt):
        return [1, 2]

    async def postprocess(output, validate, **kwargs):
        records.append((kwargs["session_id"], output.response_ids, output.extra_fields["rose_tree_metadata"]))

    monkeypatch.setattr(rose_agent_loop_tq.tq, "async_kv_put", put)
    monkeypatch.setattr(rose_agent_loop_tq, "_seed_for_prompt", lambda *_: 3)
    worker = RoseAgentLoopWorkerTQBase.__new__(RoseAgentLoopWorkerTQBase)
    worker.rose_config = SimpleNamespace(
        num_trajectories=5, top_k=20, epsilon=epsilon, root_prefetch_per_worker=prefetch_limit
    )
    worker.rollout_config = SimpleNamespace(n=5, seed=0)
    worker._prefetched_roots = set()
    worker._make_agent_loop = lambda: SimpleNamespace(build_prompt=build_prompt, generate_from_prefix=generate)
    worker._agent_loop_postprocess = postprocess
    worker.semantic_scorer = SimpleNamespace(score=lambda ids, scores, valid: scores[:, 0].copy())
    return worker, statuses, records


def _generated_leaf(index, prefix, scores, valid=None):
    output = SimpleNamespace(
        response_ids=[*prefix, 10 * index + 1, 10 * index + 2],
        response_logprobs=[-0.1] * (len(prefix) + 2),
        metrics=SimpleNamespace(generate_sequences=0.1),
        extra_fields={"global_steps": 3},
    )
    return (
        output,
        np.zeros((2, 2), dtype=np.int32),
        np.array([[scores[0], 0.0], [scores[1], 0.0]], dtype=np.float32),
        np.ones((2, 2), dtype=np.bool_) if valid is None else valid,
    )


async def _run_mock_prompt(worker, uid="q"):
    await worker._run_prompt({"uid": uid, "raw_prompt": []}, {}, {"validate": False, "step": 4})


def test_root_prefetch_finishes_out_of_order_but_preserves_tree(monkeypatch):
    async def run(prefetch_limit):
        finished = []
        future_root_finished = asyncio.Event()

        async def generate(*, request_id, prefix_ids, **kwargs):
            index = int(request_id.rsplit("-", 1)[1])
            if prefetch_limit and index == 0:
                await future_root_finished.wait()
            if index == 3:
                future_root_finished.set()
            finished.append(index)
            return _generated_leaf(index, prefix_ids, [0.1, 0.9 if index == 3 else 0.5])

        worker, statuses, records = _mock_rollout_worker(monkeypatch, generate, prefetch_limit=prefetch_limit)
        await asyncio.wait_for(_run_mock_prompt(worker), timeout=3)
        assert statuses == [("q", "running"), ("q", "finished")]
        assert not worker._prefetched_roots
        return finished, records

    serial_order, serial = asyncio.run(run(prefetch_limit=0))
    parallel_order, parallel = asyncio.run(run(prefetch_limit=2))

    assert serial_order == [0, 1, 2, 3, 4]
    assert parallel_order.index(3) < parallel_order.index(0)
    assert parallel == serial
    assert parallel[2][2]["parent_trajectory_id"] == 0
    assert parallel[4][2]["parent_trajectory_id"] == 3


def test_root_prefetch_falls_back_when_no_pivot_is_valid(monkeypatch):
    async def generate(*, request_id, prefix_ids, **kwargs):
        assert not prefix_ids
        index = int(request_id.rsplit("-", 1)[1])
        return _generated_leaf(index, prefix_ids, [0.1, 0.2], np.zeros((2, 2), dtype=np.bool_))

    worker, statuses, records = _mock_rollout_worker(monkeypatch, generate, prefetch_limit=2)
    asyncio.run(_run_mock_prompt(worker))

    assert statuses == [("q", "running"), ("q", "finished")]
    assert len(records) == 5
    assert all(record[2]["root_restart"] for record in records)


def test_root_prefetch_limit_is_shared_by_trees_on_the_worker(monkeypatch):
    async def run():
        initial_requests_started = asyncio.Event()
        release_requests = asyncio.Event()
        requests = []

        async def generate(*, request_id, prefix_ids, **kwargs):
            requests.append(request_id)
            if len(requests) == 3:
                initial_requests_started.set()
            await release_requests.wait()
            index = int(request_id.rsplit("-", 1)[1])
            return _generated_leaf(index, prefix_ids, [0.1, 0.2])

        worker, statuses, _ = _mock_rollout_worker(monkeypatch, generate, prefetch_limit=1)
        tree_a = asyncio.create_task(_run_mock_prompt(worker, uid="a"))
        tree_b = asyncio.create_task(_run_mock_prompt(worker, uid="b"))
        await initial_requests_started.wait()
        assert sorted(requests) == ["rose-a-0", "rose-a-1", "rose-b-0"]
        assert len(worker._prefetched_roots) == 1

        release_requests.set()
        await asyncio.gather(tree_a, tree_b)
        assert len(requests) == len(set(requests)) == 10
        assert statuses.count(("a", "finished")) == statuses.count(("b", "finished")) == 1
        assert not worker._prefetched_roots

    async def bounded_run():
        await asyncio.wait_for(run(), timeout=3)

    asyncio.run(bounded_run())


@pytest.mark.parametrize("cancel_prompt", [False, True])
def test_root_prefetch_drains_inflight_before_terminal_failure(monkeypatch, cancel_prompt):
    async def run():
        sibling_started = asyncio.Event()
        foreground_failed = asyncio.Event()
        release_requests = asyncio.Event()
        requests = []

        async def generate(*, request_id, prefix_ids, **kwargs):
            index = int(request_id.rsplit("-", 1)[1])
            requests.append(index)
            if index == 0 and not cancel_prompt:
                await sibling_started.wait()
                foreground_failed.set()
                raise RuntimeError("simulated engine failure")
            if index == 1:
                sibling_started.set()
            await release_requests.wait()
            return _generated_leaf(index, prefix_ids, [0.1, 0.2])

        worker, statuses, records = _mock_rollout_worker(monkeypatch, generate, prefetch_limit=1)
        prompt_task = asyncio.create_task(_run_mock_prompt(worker))
        await sibling_started.wait()
        if cancel_prompt:
            prompt_task.cancel()
        else:
            await foreground_failed.wait()
        await asyncio.sleep(0)
        assert requests == [0, 1]
        assert statuses == [("q", "running")]
        assert not prompt_task.done()

        release_requests.set()
        if cancel_prompt:
            with pytest.raises(asyncio.CancelledError):
                await prompt_task
        else:
            await prompt_task
        assert requests == [0, 1]
        assert statuses == [("q", "running"), ("q", "failure")]
        assert not records
        assert not worker._prefetched_roots

    async def bounded_run():
        await asyncio.wait_for(run(), timeout=3)

    asyncio.run(bounded_run())


def test_extract_advantage_extra_fields_preserves_object_metadata():
    metadata = [{"tree_id": "a"}, {"tree_id": "b"}]
    extracted = _extract_advantage_extra_fields(
        [{"rose_tree_metadata": metadata[0]}, {"rose_tree_metadata": metadata[1]}],
        ["rose_tree_metadata"],
    )

    assert extracted["rose_tree_metadata"].shape == (2,)
    assert extracted["rose_tree_metadata"].tolist() == metadata


def test_extract_advantage_extra_fields_rejects_missing_rows():
    with pytest.raises(KeyError, match="missing from rows"):
        _extract_advantage_extra_fields(
            [{"rose_tree_metadata": {"tree_id": "a"}}, {}],
            ["rose_tree_metadata"],
        )


def test_generate_from_prefix_consumes_topk_and_preserves_prefix():
    class FakeServer:
        def __init__(self):
            self.request = None

        async def generate(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(
                token_ids=[13, 14],
                log_probs=[-0.3, -0.4],
                num_preempted=0,
                extra_fields={
                    "global_steps": 3,
                    "min_global_steps": 3,
                    "max_global_steps": 3,
                    ROSE_TOPK_TOKEN_IDS_FIELD: np.array([[13, 15], [14, 16]], dtype=np.int32),
                    ROSE_TOPK_LOGPROBS_FIELD: np.array([[-0.3, -1.0], [-0.4, -1.1]], dtype=np.float32),
                    ROSE_TOPK_VALID_MASK_FIELD: np.ones((2, 2), dtype=np.bool_),
                },
            )

    async def run():
        server = FakeServer()
        agent_loop = RoseAgentLoop.__new__(RoseAgentLoop)
        agent_loop.rollout_config = SimpleNamespace(response_length=4)
        agent_loop.server_manager = server

        output, topk_ids, topk_logprobs, topk_valid_mask = await agent_loop.generate_from_prefix(
            request_id="rose-test",
            prompt_ids=[1, 2],
            prefix_ids=[11, 12],
            prefix_logprobs=[-0.1, -0.2],
            sampling_params={"temperature": 1.0, "logprobs": 2},
        )

        assert server.request["prompt_ids"] == [1, 2, 11, 12]
        assert server.request["sampling_params"]["max_tokens"] == 2
        assert output.response_ids == [11, 12, 13, 14]
        assert output.response_logprobs == [-0.1, -0.2, -0.3, -0.4]
        assert output.extra_fields["global_steps"] == 3
        assert ROSE_TOPK_TOKEN_IDS_FIELD not in output.extra_fields
        np.testing.assert_array_equal(topk_ids, [[13, 15], [14, 16]])
        np.testing.assert_allclose(topk_logprobs, [[-0.3, -1.0], [-0.4, -1.1]])
        np.testing.assert_array_equal(topk_valid_mask, np.ones((2, 2), dtype=np.bool_))

    asyncio.run(run())


def test_compute_rose_rollout_metrics_ignores_padding_and_reports_timing():
    rows = [
        {
            "rose_tree_metadata": {"path_node_ids": [0, 1]},
            "rose_semantic_score_seconds": 0.25,
            "rose_generation_seconds": 1.0,
            "rose_prefix_reuse_tokens": 0,
            "rose_new_generated_tokens": 4,
            "rose_root_restart": True,
            "rose_branch_pos": 0,
            "rose_semantic_entropy_max": 0.4,
            "rose_topk_payload_bytes": 100,
        },
        {
            "rose_tree_metadata": {"path_node_ids": [0, 2, 3]},
            "rose_semantic_score_seconds": 0.25,
            "rose_generation_seconds": 1.0,
            "rose_prefix_reuse_tokens": 2,
            "rose_new_generated_tokens": 2,
            "rose_root_restart": False,
            "rose_branch_pos": 2,
            "rose_semantic_entropy_max": 0.8,
            "rose_topk_payload_bytes": 50,
        },
        {},
    ]

    metrics = _compute_rose_rollout_metrics(rows, np.array([True, True, False]))

    assert metrics["rose/root_restart_ratio"] == pytest.approx(0.5)
    assert metrics["rose/prefix_reuse_tokens"] == pytest.approx(1.0)
    assert metrics["rose/tree_depth_max"] == pytest.approx(2.0)
    assert metrics["rose/semantic_entropy_max"] == pytest.approx(0.8)
    assert metrics["rose/semantic_tokens_per_second"] == pytest.approx(12.0)
    assert metrics["rose/semantic_score_fraction_of_generation"] == pytest.approx(0.25)
