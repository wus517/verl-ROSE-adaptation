import logging
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput
from verl.workers.rollout.logprobs import (
    ROSE_TOPK_LOGPROBS_FIELD,
    ROSE_TOPK_TOKEN_IDS_FIELD,
    ROSE_TOPK_VALID_MASK_FIELD,
    RoseCheckpoint,
)
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class RoseAgentLoop(AgentLoopBase):
    """Single-turn token-in/token-out helper used by the ROSE tree worker."""

    # async def build_prompt(self, raw_prompt: list[dict[str, Any]]) -> list[int]:
    #     messages = list(raw_prompt)
    #     multi_modal_data = await self.process_multi_modal_info(messages)
    #     if multi_modal_data:
    #         raise ValueError("ROSE currently supports text-only prompts")
    #     return await self.ct_build_initial_tokens(messages)

    async def build_prompt(self, raw_prompt: list[dict[str, Any]]) -> list[int]:
        messages = list(raw_prompt)
        multi_modal_data = await self.process_multi_modal_info(messages)

        # print(
        #     "[ROSE_PROMPT_PATH]",
        #     f"file={__file__}",
        #     f"pid={os.getpid()}",
        #     f"tokenizer={type(self.tokenizer).__name__}",
        #     f"processor={type(self.processor).__name__ if self.processor is not None else None}",
        #     f"builder={type(self.continuous_token_builder).__name__}",
        #     f"multimodal_keys={list(multi_modal_data.keys())}",
        #     flush=True,
        # )

        if multi_modal_data:
            raise ValueError(
                f"ROSE currently supports text-only prompts, but got multimodal keys: {list(multi_modal_data.keys())}"
            )

        prompt_ids = await self.ct_build_initial_tokens(messages)
        # print(
        #     "[ROSE_PROMPT]",
        #     f"file={__file__}",
        #     f"pid={os.getpid()}",
        #     f"prompt_len={len(prompt_ids)}",
        #     f"prompt_ids_head={prompt_ids[:100]}",
        #     f"prompt_ids_tail={prompt_ids[-100:]}",
        #     f"decoded={self.tokenizer.decode(prompt_ids[:300], skip_special_tokens=False)!r}",
        #     flush=True,
        # )
        return prompt_ids

    async def generate_from_prefix(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        prefix_ids: list[int],
        prefix_logprobs: list[float],
        sampling_params: dict[str, Any],
        priority: int = 0,
    ) -> tuple[AgentLoopOutput, np.ndarray, np.ndarray, np.ndarray]:
        request = self._continuation_request(request_id, prompt_ids, prefix_ids, sampling_params, priority)
        started = time.perf_counter()
        token_output = await self.server_manager.generate(**request)
        try:
            topk_token_ids = np.asarray(token_output.extra_fields.pop(ROSE_TOPK_TOKEN_IDS_FIELD))
            topk_logprobs = np.asarray(token_output.extra_fields.pop(ROSE_TOPK_LOGPROBS_FIELD))
            topk_valid_mask = np.asarray(token_output.extra_fields.pop(ROSE_TOPK_VALID_MASK_FIELD))
        except KeyError as exc:
            raise RuntimeError("ROSE rollout requires packed top-k logprobs from the vLLM server") from exc

        output = self._continuation_output(token_output, prompt_ids, prefix_ids, prefix_logprobs, started)
        expected_length = len(output.response_ids) - len(prefix_ids)
        if topk_token_ids.shape[0] != expected_length:
            raise RuntimeError(
                f"ROSE top-k length {topk_token_ids.shape[0]} does not match continuation {expected_length}"
            )
        return output, topk_token_ids, topk_logprobs, topk_valid_mask

    async def generate_staged(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        prefix_ids: list[int],
        prefix_logprobs: list[float],
        sampling_params: dict[str, Any],
        checkpoints: tuple[int, ...],
        on_checkpoint: Callable[[RoseCheckpoint], Awaitable[None]],
        priority: int = 0,
    ) -> AgentLoopOutput:
        request = self._continuation_request(request_id, prompt_ids, prefix_ids, sampling_params, priority)
        started = time.perf_counter()
        if checkpoints:
            token_output = await self.server_manager.generate_with_checkpoints(
                **request,
                checkpoints=tuple(length - len(prefix_ids) for length in checkpoints),
                on_checkpoint=on_checkpoint,
            )
        else:
            request["sampling_params"]["logprobs"] = 0
            token_output = await self.server_manager.generate(**request)
        if token_output.stop_reason != "completed":
            raise RuntimeError(f"ROSE request {request_id} did not complete: {token_output.stop_reason}")
        return self._continuation_output(token_output, prompt_ids, prefix_ids, prefix_logprobs, started)

    def _continuation_request(
        self,
        request_id: str,
        prompt_ids: list[int],
        prefix_ids: list[int],
        sampling_params: dict[str, Any],
        priority: int,
    ) -> dict[str, Any]:
        remaining_tokens = self.rollout_config.response_length - len(prefix_ids)
        if remaining_tokens < 1:
            raise ValueError("ROSE branch prefix leaves no response token budget")
        return {
            "request_id": request_id,
            "prompt_ids": [*prompt_ids, *prefix_ids],
            "sampling_params": {**sampling_params, "max_tokens": remaining_tokens},
            "priority": int(priority),
        }

    def _continuation_output(
        self,
        token_output: TokenOutput,
        prompt_ids: list[int],
        prefix_ids: list[int],
        prefix_logprobs: list[float],
        started: float,
    ) -> AgentLoopOutput:
        generate_seconds = time.perf_counter() - started
        remaining_tokens = self.rollout_config.response_length - len(prefix_ids)
        continuation_ids = list(token_output.token_ids[:remaining_tokens])
        continuation_logprobs = list((token_output.log_probs or [])[: len(continuation_ids)])
        if not continuation_ids:
            raise RuntimeError("ROSE rollout returned an empty continuation")
        if len(continuation_logprobs) != len(continuation_ids):
            raise RuntimeError(
                f"ROSE rollout returned {len(continuation_logprobs)} sampled logprobs for "
                f"{len(continuation_ids)} tokens"
            )

        response_ids = [*prefix_ids, *continuation_ids]
        metrics = AgentLoopMetrics(
            generate_sequences=generate_seconds,
            num_preempted=token_output.num_preempted if token_output.num_preempted is not None else -1,
        )
        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=[1] * len(response_ids),
            response_logprobs=[*prefix_logprobs, *continuation_logprobs],
            num_turns=2,
            metrics=metrics,
            extra_fields=token_output.extra_fields,
        )
        output.extra_fields.update({"turn_scores": [], "tool_rewards": []})
        return output

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        prompt_ids = await self.build_prompt(kwargs["raw_prompt"])
        output, _, _, _ = await self.generate_from_prefix(
            request_id=str(kwargs["uid"]),
            prompt_ids=prompt_ids,
            prefix_ids=[],
            prefix_logprobs=[],
            sampling_params=sampling_params,
            priority=int(kwargs.get("priority", 0)),
        )
        return output
