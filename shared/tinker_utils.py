"""Unified Tinker client, renderer, and budget-tracked training/sampling helpers."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import tinker
import tml_renderers
from tinker import types
from tml_renderers import chat

from shared.budget import BudgetTracker


def ensure_tinker_api_key() -> str:
    """Return TINKER_API_KEY from env or macOS Keychain without printing it."""
    key = os.environ.get("TINKER_API_KEY")
    if key:
        return key
    out = subprocess.check_output(
        ["security", "find-generic-password", "-s", "tinker-api-key", "-w"],
        text=True,
    ).strip()
    if not out:
        raise RuntimeError("Could not retrieve tinker-api-key from macOS Keychain")
    os.environ["TINKER_API_KEY"] = out
    return out


def get_renderer(model_id: str):
    """Return the matching tml_renderers renderer for a Tinker model_id."""
    mid = model_id.lower()
    if "inkling-2" in mid:
        return tml_renderers.renderers.Inkling2()
    if "qwen4" in mid:
        return tml_renderers.renderers.Qwen4()
    if "qwen3.8" in mid:
        return tml_renderers.renderers.Qwen38()
    if "qwen3.6" in mid:
        return tml_renderers.renderers.Qwen36()
    if "qwen3.5" in mid:
        return tml_renderers.renderers.Qwen35()
    if "nemotron-3" in mid:
        return tml_renderers.renderers.Nemotron3()
    if "gpt-oss" in mid:
        return tml_renderers.renderers.GptOss()
    raise ValueError(f"No renderer mapping for model_id={model_id!r}")


def render_chat_prompt(renderer, messages: Sequence[Dict[str, str]]) -> List[int]:
    """Render OpenAI-format chat messages for completion and return token IDs."""
    oai = chat.OpenAIMessage.from_openai_chat_dicts(list(messages))
    rendered = renderer.render_for_completion(oai)
    spans = rendered[0] if isinstance(rendered, tuple) else rendered
    mi = tml_renderers.tinker.token_spans_to_tinker_model_input(spans)
    return list(mi.to_ints())


def render_sft_example(
    renderer, messages: Sequence[Dict[str, str]]
) -> Tuple[List[int], List[float]]:
    """Render OpenAI-format chat messages for SFT; return (unshifted_tokens, unshifted_weights)."""
    oai = chat.OpenAIMessage.from_openai_chat_dicts(list(messages))
    examples = renderer.render_for_sft(oai)
    ex = examples[0] if isinstance(examples, list) else examples
    mi, weights = tml_renderers.tinker.training_example_to_tinker_model_input_and_weights(ex)
    return list(mi.to_ints()), [float(w) for w in weights]


def encode_text(renderer, text: str) -> List[int]:
    return list(renderer.tokenizer.encode_ordinary(text))


def decode_tokens(renderer, token_ids: Sequence[int]) -> str:
    return renderer.tokenizer.decode(list(token_ids))


def stop_tokens(renderer) -> List[int]:
    return list(renderer.stop())


@dataclass
class SampledRollout:
    tokens: List[int]
    text: str
    logprobs: List[float]


class BudgetedTinkerSession:
    """Thin wrapper around Tinker ServiceClient with hard BudgetTracker enforcement."""

    def __init__(self, model_id: str, budget: BudgetTracker) -> None:
        ensure_tinker_api_key()
        self.model_id = model_id
        self.budget = budget
        self.renderer = get_renderer(model_id)
        self.service = tinker.ServiceClient()

    def create_sampling_client(self, base_model: Optional[str] = None) -> tinker.SamplingClient:
        return self.service.create_sampling_client(
            base_model=base_model or self.model_id
        ).result()

    def create_lora_training_client(
        self, rank: int = 16, seed: Optional[int] = 42
    ) -> tinker.TrainingClient:
        return self.service.create_lora_training_client(
            base_model=self.model_id,
            rank=rank,
            seed=seed,
        ).result()

    def sample_batch(
        self,
        sampler: tinker.SamplingClient,
        prompts_tokens: Sequence[Sequence[int]],
        *,
        num_samples: int = 1,
        max_tokens: int = 512,
        temperature: float = 0.8,
        top_p: float = 0.95,
        stop: Optional[Sequence[int]] = None,
        note: str = "sample",
    ) -> List[List[SampledRollout]]:
        """Fire parallel sample requests with pre-flight budget accounting."""
        stop_ids = list(stop) if stop is not None else stop_tokens(self.renderer)
        params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop_ids,
        )
        # Pre-flight estimate: prefill once + sample worst-case or actual post-check
        total_prefill = sum(len(p) for p in prompts_tokens)
        self.budget.check_and_record("prefill", total_prefill, note=f"{note}:prefill")

        futures = [
            sampler.sample(
                prompt=types.ModelInput.from_ints(list(p)),
                num_samples=num_samples,
                sampling_params=params,
            )
            for p in prompts_tokens
        ]
        all_results: List[List[SampledRollout]] = []
        total_sampled = 0
        for fut in futures:
            res = fut.result()
            group: List[SampledRollout] = []
            for seq in res.sequences:
                toks = list(seq.tokens)
                lps = [float(x) for x in (seq.logprobs or [])]
                total_sampled += len(toks)
                group.append(
                    SampledRollout(
                        tokens=toks,
                        text=decode_tokens(self.renderer, toks),
                        logprobs=lps,
                    )
                )
            all_results.append(group)
        self.budget.check_and_record("sample", total_sampled, note=f"{note}:sample")
        return all_results

    def score_prompt_logprobs_batch(
        self,
        sampler: tinker.SamplingClient,
        sequences: Sequence[Sequence[int]],
        *,
        topk: int = 1,
        note: str = "score_logprobs",
    ) -> List[Tuple[List[Optional[float]], List[Optional[List[Tuple[int, float]]]]]]:
        """Compute prompt logprobs (and optional top-k max logprobs) via cheap prefill."""
        total_prefill = sum(len(s) for s in sequences)
        self.budget.check_and_record("prefill", total_prefill, note=note)
        self.budget.check_and_record("sample", len(sequences), note=f"{note}:dummy_tok")

        params = types.SamplingParams(max_tokens=1, temperature=0.0)
        futures = [
            sampler.sample(
                prompt=types.ModelInput.from_ints(list(seq)),
                num_samples=1,
                sampling_params=params,
                include_prompt_logprobs=True,
                topk_prompt_logprobs=topk,
            )
            for seq in sequences
        ]
        out = []
        for fut in futures:
            res = fut.result()
            out.append((list(res.prompt_logprobs or []), list(res.topk_prompt_logprobs or [])))
        return out

    def forward_backward_ce(
        self,
        tc: tinker.TrainingClient,
        sequences: Sequence[Sequence[int]],
        weights_unshifted: Sequence[Sequence[float]],
        *,
        note: str = "ce_train",
    ) -> types.ForwardBackwardOutput:
        """Run weighted cross-entropy forward_backward with standard 1-token shift."""
        datums: List[types.Datum] = []
        total_tokens = 0
        for seq, w in zip(sequences, weights_unshifted):
            if len(seq) < 2:
                continue
            assert len(seq) == len(w), f"seq len {len(seq)} != weights len {len(w)}"
            inp = list(seq[:-1])
            tgt = list(seq[1:])
            w_shifted = [float(x) for x in w[1:]]
            total_tokens += len(inp)
            datums.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(inp),
                    loss_fn_inputs={"target_tokens": tgt, "weights": w_shifted},
                )
            )
        self.budget.check_and_record("train", total_tokens, note=note)
        return tc.forward_backward(datums, loss_fn="cross_entropy").result()

    def forward_backward_rl(
        self,
        tc: tinker.TrainingClient,
        prompt_lens: Sequence[int],
        full_sequences: Sequence[Sequence[int]],
        sampling_logprobs: Sequence[Sequence[float]],
        advantages: Sequence[float],
        *,
        loss_fn: str = "importance_sampling",
        note: str = "rl_train",
    ) -> types.ForwardBackwardOutput:
        """Run RL policy-gradient update (GRPO / importance_sampling) on completions."""
        datums: List[types.Datum] = []
        total_tokens = 0
        for p_len, full_seq, comp_lps, adv in zip(
            prompt_lens, full_sequences, sampling_logprobs, advantages
        ):
            if len(full_seq) < 2:
                continue
            inp = list(full_seq[:-1])
            tgt = list(full_seq[1:])
            comp_len = len(full_seq) - p_len
            if len(comp_lps) != comp_len:
                raise ValueError(
                    f"sampling_logprobs len {len(comp_lps)} != completion len {comp_len}"
                )
            n_prompt_targets = p_len - 1
            logprobs_shifted = [0.0] * n_prompt_targets + [float(x) for x in comp_lps]
            adv_shifted = [0.0] * n_prompt_targets + [float(adv)] * comp_len
            total_tokens += len(inp)
            datums.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(inp),
                    loss_fn_inputs={
                        "target_tokens": tgt,
                        "logprobs": logprobs_shifted,
                        "advantages": adv_shifted,
                    },
                )
            )
        self.budget.check_and_record("train", total_tokens, note=note)
        return tc.forward_backward(datums, loss_fn=loss_fn).result()

    def optim_step(
        self,
        tc: tinker.TrainingClient,
        learning_rate: float = 1e-4,
        grad_clip_norm: float = 1.0,
    ) -> types.OptimStepResponse:
        return tc.optim_step(
            adam_params=types.AdamParams(
                learning_rate=learning_rate,
                grad_clip_norm=grad_clip_norm,
            )
        ).result()
