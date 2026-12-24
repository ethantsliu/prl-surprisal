"""Runner for Experiment #3: Goldilocks Surprisal-Gated Mid-Training (CPT) on Tinker.

Compares 5 matched-budget token-weighting arms on identical document order, batch size,
LR, LoRA rank, seed, and global mean(w_t) == 1.0:
  - uniform: standard CPT (all weights = 1.0)
  - hard_top: RHO-1 hard-token mining (top `keep_frac` highest-surprisal tokens)
  - pedagogical_low: PRL-style spike suppression (sigmoid(kappa * (high_nats - s_t)))
  - goldilocks_band: double-sigmoid bandpass (suppresses both trivial and spike tokens)
  - goldilocks_quantile: middle `keep_frac` quantile band (matched active fraction to hard_top)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from exp_goldilocks.data import (
    CPTDocument,
    DatasetBundle,
    answers_match,
    extract_boxed_answer,
    load_goldilocks_datasets,
)
from shared.budget import MODEL_RATES, BudgetExceededError, BudgetTracker
from shared.surprisal import midtraining_token_weights
from shared.tinker_utils import (
    BudgetedTinkerSession,
    encode_text,
    render_chat_prompt,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_ARMS = [
    "uniform",
    "hard_top",
    "pedagogical_low",
    "goldilocks_band",
    "goldilocks_quantile",
]


def call_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 6,
    base_delay: float = 2.0,
    max_delay: float = 45.0,
    label: str = "tinker_call",
) -> Any:
    """Retry transient API/rate-limit errors with exponential backoff; never retry budget/logic errors."""
    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (BudgetExceededError, ValueError, AssertionError, KeyError, TypeError):
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            delay = min(max_delay, base_delay * (2.0 ** attempt)) * (0.8 + 0.4 * random.random())
            print(
                f"[retry] {label} failed (attempt {attempt + 1}/{max_retries + 1}): "
                f"{type(exc).__name__}: {exc}. Sleeping {delay:.1f}s...",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"{label} failed unexpectedly") from last_exc


def extract_active_surprisals(
    tokens: Sequence[int],
    prompt_logprobs: Sequence[Optional[float]],
) -> np.ndarray:
    """Convert Tinker prompt_logprobs into active-token surprisals aligned to tokens[1:].

    Tinker returns `prompt_logprobs` with `len(prompt_logprobs) == len(tokens)`:
      - `prompt_logprobs[0]` is None (no conditioning prefix for tokens[0])
      - `prompt_logprobs[i]` = log p(tokens[i] | tokens[:i]) for i = 1..L-1
    Thus `surprisals[j] = -prompt_logprobs[j + 1]` corresponds 1:1 with predicting
    `tgt[j] = tokens[j + 1]` in `forward_backward_ce`.
    """
    if len(tokens) < 2:
        return np.asarray([], dtype=np.float64)
    if len(prompt_logprobs) != len(tokens):
        raise ValueError(
            f"prompt_logprobs len {len(prompt_logprobs)} != tokens len {len(tokens)}"
        )
    out = np.empty(len(tokens) - 1, dtype=np.float64)
    for i in range(1, len(tokens)):
        lp = prompt_logprobs[i]
        if lp is None or not math.isfinite(float(lp)):
            raise ValueError(f"Invalid prompt_logprob at index {i}: {lp!r}")
        out[i - 1] = max(0.0, -float(lp))
    return out


def build_corpus_unshifted_weights(
    docs_tokens: Sequence[Sequence[int]],
    docs_surprisals: Sequence[Sequence[float]],
    mode: str,
    *,
    keep_frac: float = 0.5,
    low_nats: float = 0.3,
    high_nats: float = 3.5,
    kappa: float = 2.0,
    normalize_mean_one: bool = True,
) -> Tuple[List[List[float]], Dict[str, float]]:
    """Compute per-document unshifted weights `[0.0] + w_active` with global corpus normalization.

    Global computation guarantees:
      1. Quantile thresholds (`hard_top`, `goldilocks_quantile`) are corpus-level.
      2. `mean(w_active) == 1.0` across all active training tokens in every arm, matching
         total effective gradient/loss weight across arms.
      3. `w_unshifted[i]` aligns 1:1 with predicting `tokens[i]` when `forward_backward_ce`
         shifts `w_shifted = w_unshifted[1:]` against `tgt = tokens[1:]`.
    """
    if len(docs_tokens) != len(docs_surprisals):
        raise ValueError("docs_tokens and docs_surprisals length mismatch")

    lengths: List[int] = []
    flat_parts: List[np.ndarray] = []
    for toks, surp in zip(docs_tokens, docs_surprisals):
        expected = max(0, len(toks) - 1)
        s_arr = np.asarray(surp, dtype=np.float64)
        if s_arr.size != expected:
            raise ValueError(
                f"Expected {expected} active surprisals for doc of len {len(toks)}, got {s_arr.size}"
            )
        lengths.append(expected)
        if expected > 0:
            flat_parts.append(s_arr)

    if not flat_parts:
        return [[0.0] * len(t) for t in docs_tokens], {
            "n_active_tokens": 0,
            "mean_active_weight": 0.0,
            "std_active_weight": 0.0,
            "active_frac_nonzero": 0.0,
            "ess_frac": 0.0,
        }

    all_s = np.concatenate(flat_parts)
    all_w = midtraining_token_weights(
        all_s,
        mode,
        keep_frac=keep_frac,
        low_nats=low_nats,
        high_nats=high_nats,
        kappa=kappa,
        normalize_mean_one=normalize_mean_one,
    )

    unshifted: List[List[float]] = []
    cursor = 0
    for toks, active_len in zip(docs_tokens, lengths):
        if len(toks) == 0:
            unshifted.append([])
        elif len(toks) == 1:
            unshifted.append([0.0])
        else:
            w_slice = all_w[cursor : cursor + active_len]
            cursor += active_len
            unshifted.append([0.0] + [float(x) for x in w_slice])

    n_act = int(all_w.size)
    sum_w = float(np.sum(all_w))
    sum_w2 = float(np.sum(all_w * all_w))
    ess_frac = (sum_w * sum_w) / (n_act * sum_w2) if sum_w2 > 1e-12 else 0.0
    stats = {
        "n_active_tokens": n_act,
        "mean_active_weight": float(np.mean(all_w)),
        "std_active_weight": float(np.std(all_w)),
        "active_frac_nonzero": float(np.mean(all_w > 1e-6)),
        "active_frac_gt_0p1": float(np.mean(all_w > 0.1)),
        "ess_frac": float(ess_frac),
        "weighted_mean_surprisal": float(np.sum(all_w * all_s) / max(sum_w, 1e-12)),
    }
    return unshifted, stats


def summarize_surprisal_distribution(docs_surprisals: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """Return summary percentiles and tail fractions of active-token surprisals."""
    flat = np.concatenate([np.asarray(s, dtype=np.float64) for s in docs_surprisals if len(s) > 0])
    pct_keys = [10, 25, 50, 75, 90, 95, 99]
    pcts = np.percentile(flat, pct_keys)
    return {
        "n_active_tokens": int(flat.size),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "percentiles": {f"p{k}": float(v) for k, v in zip(pct_keys, pcts)},
        "frac_gt_2": float(np.mean(flat > 2.0)),
        "frac_gt_3p5": float(np.mean(flat > 3.5)),
        "frac_gt_4": float(np.mean(flat > 4.0)),
        "frac_gt_6": float(np.mean(flat > 6.0)),
    }


def compute_nll_and_buckets(
    docs_tokens: Sequence[Sequence[int]],
    docs_logprobs: Sequence[Sequence[Optional[float]]],
    *,
    base_surprisals: Optional[Sequence[Sequence[float]]] = None,
    low_nats: float = 0.3,
    high_nats: float = 3.5,
) -> Dict[str, Any]:
    """Compute token-mean NLL, doc-mean NLL/SE, and base-surprisal bucketed NLL."""
    per_doc_surps = [
        extract_active_surprisals(toks, lps)
        for toks, lps in zip(docs_tokens, docs_logprobs)
    ]
    doc_means = np.asarray([float(np.mean(s)) for s in per_doc_surps if s.size > 0], dtype=np.float64)
    flat_eval = np.concatenate([s for s in per_doc_surps if s.size > 0])

    result: Dict[str, Any] = {
        "n_docs": len(docs_tokens),
        "n_active_tokens": int(flat_eval.size),
        "token_mean_nll": float(np.mean(flat_eval)),
        "doc_mean_nll": float(np.mean(doc_means)),
        "doc_se_nll": float(np.std(doc_means, ddof=1) / math.sqrt(len(doc_means)))
        if len(doc_means) > 1
        else 0.0,
    }

    if base_surprisals is not None:
        flat_base = np.concatenate(
            [np.asarray(s, dtype=np.float64) for s in base_surprisals if len(s) > 0]
        )
        if flat_base.size != flat_eval.size:
            raise ValueError(
                f"base_surprisals size {flat_base.size} != eval size {flat_eval.size}"
            )
        buckets = {
            "easy": flat_base < low_nats,
            "goldilocks": (flat_base >= low_nats) & (flat_base <= high_nats),
            "spike": flat_base > high_nats,
        }
        bucket_stats: Dict[str, Dict[str, float]] = {}
        for name, mask in buckets.items():
            cnt = int(np.sum(mask))
            bucket_stats[name] = {
                "n_tokens": cnt,
                "frac_tokens": float(cnt / flat_eval.size) if flat_eval.size > 0 else 0.0,
                "mean_nll": float(np.mean(flat_eval[mask])) if cnt > 0 else float("nan"),
            }
        result["buckets"] = bucket_stats
    return result


def score_sequences_chunked(
    session: BudgetedTinkerSession,
    sampler: Any,
    sequences: Sequence[Sequence[int]],
    *,
    chunk_size: int = 16,
    note: str = "score",
) -> List[List[Optional[float]]]:
    """Score prompt logprobs in chunks with retry/backoff."""
    all_lps: List[List[Optional[float]]] = []
    for start in range(0, len(sequences), chunk_size):
        chunk = sequences[start : start + chunk_size]
        res = call_with_retry(
            lambda c=chunk, s=start: session.score_prompt_logprobs_batch(
                sampler, c, topk=0, note=f"{note}:{s}"
            ),
            label=f"{note}[{start}:{start + len(chunk)}]",
        )
        for lps, _ in res:
            all_lps.append(lps)
    return all_lps


def evaluate_accuracy(
    session: BudgetedTinkerSession,
    sampler: Any,
    target_eval_docs: Sequence[CPTDocument],
    *,
    max_eval: int = 32,
    max_tokens: int = 768,
    chunk_size: int = 8,
    note: str = "acc_eval",
) -> Dict[str, Any]:
    """Evaluate downstream greedy accuracy on held-out math problems via \\boxed{} exact match."""
    subset = list(target_eval_docs[:max_eval])
    prompts: List[List[int]] = []
    for doc in subset:
        msgs = [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem concisely. "
                    "Put your final answer inside \\boxed{}.\n\n"
                    f"{doc.problem}"
                ),
            }
        ]
        prompts.append(render_chat_prompt(session.renderer, msgs))

    n_correct = 0
    n_extracted = 0
    records: List[Dict[str, Any]] = []
    for start in range(0, len(subset), chunk_size):
        p_chunk = prompts[start : start + chunk_size]
        d_chunk = subset[start : start + chunk_size]
        rollouts = call_with_retry(
            lambda pc=p_chunk, s=start: session.sample_batch(
                sampler,
                pc,
                num_samples=1,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                note=f"{note}:{s}",
            ),
            label=f"{note}[{start}:{start + len(p_chunk)}]",
        )
        for doc, group in zip(d_chunk, rollouts):
            text = group[0].text
            pred = extract_boxed_answer(text)
            if pred is not None:
                n_extracted += 1
            ok = answers_match(pred, doc.gold_answer)
            if ok:
                n_correct += 1
            records.append(
                {
                    "doc_id": doc.doc_id,
                    "level": doc.level,
                    "gold": doc.gold_answer,
                    "pred": pred,
                    "correct": ok,
                    "gen_tokens": len(group[0].tokens),
                }
            )
    n_total = len(subset)
    return {
        "n_eval": n_total,
        "n_correct": n_correct,
        "n_extracted": n_extracted,
        "accuracy": float(n_correct / n_total) if n_total > 0 else 0.0,
        "records": records,
    }


def _cache_signature(model_id: str, docs: Sequence[CPTDocument]) -> str:
    h = hashlib.sha256()
    h.update(model_id.encode("utf-8"))
    for d in docs:
        h.update(d.doc_id.encode("utf-8"))
        h.update(f":{len(d.tokens)}:".encode("utf-8"))
    return h.hexdigest()[:16]


def load_or_compute_train_surprisals(
    session: BudgetedTinkerSession,
    base_sampler: Any,
    train_docs: Sequence[CPTDocument],
    cache_path: Path,
    *,
    chunk_size: int = 16,
) -> List[List[float]]:
    """Pre-compute and cache base-model per-token surprisals on train_docs once."""
    sig = _cache_signature(session.model_id, train_docs)
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("signature") == sig and len(cached.get("surprisals", [])) == len(train_docs):
            print(f"[cache] Loaded base train surprisals from {cache_path} (sig={sig})", flush=True)
            return cached["surprisals"]

    print(
        f"[step 1] Scoring base-model surprisals on {len(train_docs)} train docs...",
        flush=True,
    )
    seqs = [d.tokens for d in train_docs]
    lps_list = score_sequences_chunked(
        session, base_sampler, seqs, chunk_size=chunk_size, note="base_train_surprisal"
    )
    surprisals = [
        [float(x) for x in extract_active_surprisals(toks, lps)]
        for toks, lps in zip(seqs, lps_list)
    ]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "signature": sig,
        "model_id": session.model_id,
        "doc_ids": [d.doc_id for d in train_docs],
        "surprisals": surprisals,
    }
    cache_path.write_text(json.dumps(payload))
    print(f"[cache] Saved base train surprisals to {cache_path} (sig={sig})", flush=True)
    return surprisals


def train_and_eval_arm(
    session: BudgetedTinkerSession,
    bundle: DatasetBundle,
    train_surprisals: Sequence[Sequence[float]],
    base_target_surprisals: Sequence[Sequence[float]],
    arm: str,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    rank: int,
    seed: int,
    keep_frac: float,
    low_nats: float,
    high_nats: float,
    kappa: float,
    grad_clip_norm: float = 1.0,
    eval_chunk_size: int = 16,
    n_acc_eval: int = 32,
    acc_max_tokens: int = 768,
    skip_accuracy: bool = False,
) -> Dict[str, Any]:
    """Train one LoRA CPT arm with matched order/LR/weight-norm and evaluate it."""
    t0 = time.time()
    train_seqs = [d.tokens for d in bundle.train_docs]
    unshifted_weights, weight_stats = build_corpus_unshifted_weights(
        train_seqs,
        train_surprisals,
        arm,
        keep_frac=keep_frac,
        low_nats=low_nats,
        high_nats=high_nats,
        kappa=kappa,
        normalize_mean_one=True,
    )
    print(
        f"\n[arm:{arm}] weights: mean={weight_stats['mean_active_weight']:.4f}, "
        f"active(>0.1)={weight_stats['active_frac_gt_0p1']:.3f}, "
        f"ESS={weight_stats['ess_frac']:.3f}, "
        f"weighted_s={weight_stats['weighted_mean_surprisal']:.3f} nats",
        flush=True,
    )

    tc = call_with_retry(
        lambda: session.create_lora_training_client(rank=rank, seed=seed),
        label=f"{arm}:create_lora",
    )

    step_logs: List[Dict[str, Any]] = []
    n_docs = len(train_seqs)
    global_step = 0
    for ep in range(epochs):
        # IDENTICAL document shuffle order across all arms!
        order = list(range(n_docs))
        random.Random(seed + ep).shuffle(order)
        for b_start in range(0, n_docs, batch_size):
            b_idx = order[b_start : b_start + batch_size]
            b_seqs = [train_seqs[i] for i in b_idx]
            b_weights = [unshifted_weights[i] for i in b_idx]
            fb_out = call_with_retry(
                lambda bs=b_seqs, bw=b_weights, gs=global_step: session.forward_backward_ce(
                    tc, bs, bw, note=f"{arm}:step{gs}"
                ),
                label=f"{arm}:fb_step{global_step}",
            )
            call_with_retry(
                lambda: session.optim_step(tc, learning_rate=lr, grad_clip_norm=grad_clip_norm),
                label=f"{arm}:opt_step{global_step}",
            )
            batch_w_sum = sum(sum(w[1:]) for w in b_weights)
            batch_act_toks = sum(len(s) - 1 for s in b_seqs)
            metrics = dict(getattr(fb_out, "metrics", {}) or {})
            step_logs.append(
                {
                    "epoch": ep,
                    "step": global_step,
                    "batch_docs": len(b_idx),
                    "batch_active_tokens": batch_act_toks,
                    "batch_weight_mean": float(batch_w_sum / max(batch_act_toks, 1)),
                    "metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                }
            )
            global_step += 1
            if global_step == 1 or global_step % 4 == 0:
                print(
                    f"[arm:{arm}] step {global_step}/{epochs * math.ceil(n_docs / batch_size)} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )

    print(f"[arm:{arm}] Finished {global_step} steps in {time.time() - t0:.1f}s. Evaluating...", flush=True)
    sampler = call_with_retry(
        lambda: tc.save_weights_and_get_sampling_client(name=f"goldilocks_{arm}").result(),
        label=f"{arm}:save_weights_and_get_sampling_client",
    )

    target_seqs = [d.tokens for d in bundle.target_eval_docs]
    anchor_seqs = [d.tokens for d in bundle.anchor_eval_docs]
    target_lps = score_sequences_chunked(
        session, sampler, target_seqs, chunk_size=eval_chunk_size, note=f"{arm}:target_eval"
    )
    anchor_lps = score_sequences_chunked(
        session, sampler, anchor_seqs, chunk_size=eval_chunk_size, note=f"{arm}:anchor_eval"
    )
    target_eval = compute_nll_and_buckets(
        target_seqs,
        target_lps,
        base_surprisals=base_target_surprisals,
        low_nats=low_nats,
        high_nats=high_nats,
    )
    anchor_eval = compute_nll_and_buckets(anchor_seqs, anchor_lps)

    acc_eval = None
    if not skip_accuracy and n_acc_eval > 0:
        acc_eval = evaluate_accuracy(
            session,
            sampler,
            bundle.target_eval_docs,
            max_eval=n_acc_eval,
            max_tokens=acc_max_tokens,
            note=f"{arm}:acc_eval",
        )

    return {
        "arm": arm,
        "elapsed_sec": round(time.time() - t0, 2),
        "weight_stats": weight_stats,
        "n_steps": global_step,
        "step_logs": step_logs,
        "target_eval": target_eval,
        "anchor_eval": anchor_eval,
        "accuracy_eval": acc_eval,
    }


def estimate_scaleup_costs(
    token_budgets_m: Sequence[float] = (10.0, 50.0),
    n_arms: int = 5,
    models: Sequence[str] = (
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "Qwen/Qwen3.5-4B",
    ),
) -> Dict[str, Dict[str, Any]]:
    """Estimate USD cost to scale a 5-arm Goldilocks CPT sweep to 10M-50M tokens."""
    out: Dict[str, Dict[str, Any]] = {}
    for mid in models:
        r = MODEL_RATES[mid]
        per_budget: Dict[str, Any] = {}
        for m_tok in token_budgets_m:
            # 1x prefill to score base surprisals (shared across all arms) + n_arms x train
            prefill_usd = m_tok * r.prefill
            train_per_arm_usd = m_tok * r.train
            total_sweep_usd = prefill_usd + n_arms * train_per_arm_usd
            per_budget[f"{int(m_tok)}M"] = {
                "shared_prefill_usd": round(prefill_usd, 2),
                "train_per_arm_usd": round(train_per_arm_usd, 2),
                "total_5arm_usd": round(total_sweep_usd, 2),
            }
        out[mid] = {
            "prefill_rate_per_M": r.prefill,
            "train_rate_per_M": r.train,
            "projections": per_budget,
        }
    return out


def format_summary_table(results: Dict[str, Any]) -> str:
    """Format a concise plain-decimal markdown table across base and all trained arms."""
    base = results["base_eval"]
    base_t = base["target_eval"]["token_mean_nll"]
    base_a = base["anchor_eval"]["token_mean_nll"]
    base_acc = base["accuracy_eval"]["accuracy"] if base.get("accuracy_eval") else None
    base_b = base["target_eval"]["buckets"]

    lines = [
        "| Arm | Target NLL | Target Δ | Anchor Drift | Acc | Easy Δ | Goldilocks Δ | Spike Δ | ESS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    acc_str = f"{base_acc * 100:.1f}%" if base_acc is not None else "n/a"
    lines.append(
        f"| base | {base_t:.4f} | +0.0000 | +0.0000 | {acc_str} | +0.0000 | +0.0000 | +0.0000 | 1.00 |"
    )
    for arm_name, arm_res in results["arms"].items():
        t_nll = arm_res["target_eval"]["token_mean_nll"]
        t_delta = t_nll - base_t
        a_drift = arm_res["anchor_eval"]["token_mean_nll"] - base_a
        acc = arm_res["accuracy_eval"]["accuracy"] if arm_res.get("accuracy_eval") else None
        acc_s = f"{acc * 100:.1f}%" if acc is not None else "n/a"
        b = arm_res["target_eval"]["buckets"]
        d_easy = b["easy"]["mean_nll"] - base_b["easy"]["mean_nll"]
        d_gold = b["goldilocks"]["mean_nll"] - base_b["goldilocks"]["mean_nll"]
        d_spike = b["spike"]["mean_nll"] - base_b["spike"]["mean_nll"]
        ess = arm_res["weight_stats"]["ess_frac"]
        lines.append(
            f"| {arm_name} | {t_nll:.4f} | {t_delta:+.4f} | {a_drift:+.4f} | {acc_s} "
            f"| {d_easy:+.4f} | {d_gold:+.4f} | {d_spike:+.4f} | {ess:.2f} |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Experiment #3: Goldilocks Surprisal-Gated Mid-Training (CPT) on Tinker"
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--max-usd", type=float, default=0.0)
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    p.add_argument("--n-train", type=int, default=96)
    p.add_argument("--n-eval", type=int, default=40)
    p.add_argument("--n-anchor", type=int, default=24)
    p.add_argument("--n-acc-eval", type=int, default=32)
    p.add_argument("--acc-max-tokens", type=int, default=768)
    p.add_argument("--skip-accuracy", action="store_true")
    p.add_argument("--levels", nargs="+", default=["Level 4", "Level 5"])
    p.add_argument("--min-tokens", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--include-asy", action="store_true")
    p.add_argument("--spike-noise-frac", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--low-nats", type=float, default=0.3)
    p.add_argument("--high-nats", type=float, default=3.5)
    p.add_argument("--kappa", type=float, default=2.0)
    p.add_argument("--keep-frac", type=float, default=0.5)
    p.add_argument("--eval-chunk-size", type=int, default=16)
    p.add_argument("--parallel-arms", type=int, default=1, help="Number of arms to train concurrently")
    p.add_argument("--resume", action="store_true", help="Skip arms already saved in output_dir/results.json")
    p.add_argument("--output-dir", type=Path, default=Path("runs/exp_goldilocks_free"))
    return p


def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir: Path = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    cache_path = out_dir / "surprisal_cache.json"

    budget = BudgetTracker(
        model_id=args.model,
        max_usd=args.max_usd,
        log_path=out_dir / "spend.jsonl",
    )
    session = BudgetedTinkerSession(args.model, budget)

    print(
        f"[init] Model={args.model} | max_usd=${args.max_usd:.2f} | "
        f"n_train={args.n_train} | n_eval={args.n_eval} | n_anchor={args.n_anchor} | "
        f"epochs={args.epochs} | lr={args.lr} | rank={args.rank}",
        flush=True,
    )
    bundle = load_goldilocks_datasets(
        lambda txt: encode_text(session.renderer, txt),
        n_train=args.n_train,
        n_eval=args.n_eval,
        n_anchor=args.n_anchor,
        levels=args.levels,
        seed=args.seed,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        include_asy=args.include_asy,
        spike_noise_frac=args.spike_noise_frac,
    )
    train_tok_count = sum(len(d.tokens) for d in bundle.train_docs)
    eval_tok_count = sum(len(d.tokens) for d in bundle.target_eval_docs)
    anchor_tok_count = sum(len(d.tokens) for d in bundle.anchor_eval_docs)
    print(
        f"[data] train={len(bundle.train_docs)} docs ({train_tok_count} toks), "
        f"target_eval={len(bundle.target_eval_docs)} docs ({eval_tok_count} toks), "
        f"anchor_eval={len(bundle.anchor_eval_docs)} docs ({anchor_tok_count} toks)",
        flush=True,
    )

    base_sampler = call_with_retry(
        lambda: session.create_sampling_client(),
        label="create_base_sampling_client",
    )

    # Step 1: Precompute & cache base surprisals on train split once
    train_surprisals = load_or_compute_train_surprisals(
        session,
        base_sampler,
        bundle.train_docs,
        cache_path,
        chunk_size=args.eval_chunk_size,
    )
    train_surp_summary = summarize_surprisal_distribution(train_surprisals)
    print(
        f"[surprisal] train active_toks={train_surp_summary['n_active_tokens']}, "
        f"mean={train_surp_summary['mean']:.4f}, "
        f"pcts={ {k: round(v, 3) for k, v in train_surp_summary['percentiles'].items()} }",
        flush=True,
    )

    # Load prior results if --resume is set
    prior_arms: Dict[str, Dict[str, Any]] = {}
    if args.resume and results_path.exists():
        prev = json.loads(results_path.read_text())
        prior_arms = dict(prev.get("arms", {}))
        if prior_arms:
            print(f"[resume] Loaded completed arms: {list(prior_arms.keys())}", flush=True)

    # Step 2: Base model (step 0) evaluation (reuse from prior results if --resume)
    target_seqs = [d.tokens for d in bundle.target_eval_docs]
    anchor_seqs = [d.tokens for d in bundle.anchor_eval_docs]
    base_cache_path = out_dir / "base_eval_cache.json"
    if args.resume and results_path.exists() and base_cache_path.exists():
        prev = json.loads(results_path.read_text())
        base_target_surprisals = json.loads(base_cache_path.read_text())["base_target_surprisals"]
        base_target_eval = prev["base_eval"]["target_eval"]
        base_anchor_eval = prev["base_eval"]["anchor_eval"]
        base_acc_eval = prev["base_eval"]["accuracy_eval"]
        print("[resume] Reused base model (step 0) evaluation from cache.", flush=True)
    else:
        print("[step 2] Evaluating base model (step 0)...", flush=True)
        base_target_lps = score_sequences_chunked(
            session, base_sampler, target_seqs, chunk_size=args.eval_chunk_size, note="base:target_eval"
        )
        base_anchor_lps = score_sequences_chunked(
            session, base_sampler, anchor_seqs, chunk_size=args.eval_chunk_size, note="base:anchor_eval"
        )
        base_target_surprisals = [
            extract_active_surprisals(toks, lps).tolist()
            for toks, lps in zip(target_seqs, base_target_lps)
        ]
        base_cache_path.write_text(json.dumps({"base_target_surprisals": base_target_surprisals}))
        base_target_eval = compute_nll_and_buckets(
            target_seqs,
            base_target_lps,
            base_surprisals=base_target_surprisals,
            low_nats=args.low_nats,
            high_nats=args.high_nats,
        )
        base_anchor_eval = compute_nll_and_buckets(anchor_seqs, base_anchor_lps)
        base_acc_eval = None
        if not args.skip_accuracy and args.n_acc_eval > 0:
            base_acc_eval = evaluate_accuracy(
                session,
                base_sampler,
                bundle.target_eval_docs,
                max_eval=args.n_acc_eval,
                max_tokens=args.acc_max_tokens,
                note="base:acc_eval",
            )

    results: Dict[str, Any] = {
        "config": {
            "model": args.model,
            "max_usd": args.max_usd,
            "arms": list(args.arms),
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "rank": args.rank,
            "seed": args.seed,
            "low_nats": args.low_nats,
            "high_nats": args.high_nats,
            "kappa": args.kappa,
            "keep_frac": args.keep_frac,
            "n_acc_eval": args.n_acc_eval,
            "acc_max_tokens": args.acc_max_tokens,
            "skip_accuracy": args.skip_accuracy,
            "dataset": bundle.config,
        },
        "token_counts": {
            "train_total": train_tok_count,
            "train_active": train_surp_summary["n_active_tokens"],
            "target_eval_total": eval_tok_count,
            "target_eval_active": base_target_eval["n_active_tokens"],
            "anchor_eval_total": anchor_tok_count,
            "anchor_eval_active": base_anchor_eval["n_active_tokens"],
        },
        "train_surprisal_summary": train_surp_summary,
        "base_eval": {
            "target_eval": base_target_eval,
            "anchor_eval": base_anchor_eval,
            "accuracy_eval": base_acc_eval,
        },
        "arms": dict(prior_arms),
        "budget": budget.summary(),
        "scaleup_cost_estimates": estimate_scaleup_costs(),
    }
    results_path.write_text(json.dumps(results, indent=2))
    base_acc_str = f"{base_acc_eval['accuracy'] * 100:.1f}%" if base_acc_eval else "n/a"
    print(
        f"[base] target_nll={base_target_eval['token_mean_nll']:.4f} | "
        f"anchor_nll={base_anchor_eval['token_mean_nll']:.4f} | "
        f"acc={base_acc_str}",
        flush=True,
    )

    # Close initial prefill/base-eval session before training arms
    try:
        res_close = session.service.close("success", detail="base eval complete")
        if hasattr(res_close, "result"):
            res_close.result()
    except Exception:
        pass

    # Step 3: Train & evaluate all matched-budget arms (optionally in parallel)
    remaining_arms = [a for a in args.arms if a not in results["arms"]]
    def _run_one(arm_name: str) -> Tuple[str, Dict[str, Any]]:
        arm_session = BudgetedTinkerSession(args.model, budget)
        try:
            res = train_and_eval_arm(
                arm_session,
                bundle,
                train_surprisals,
                base_target_surprisals,
                arm_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                rank=args.rank,
                seed=args.seed,
                keep_frac=args.keep_frac,
                low_nats=args.low_nats,
                high_nats=args.high_nats,
                kappa=args.kappa,
                eval_chunk_size=args.eval_chunk_size,
                n_acc_eval=args.n_acc_eval,
                acc_max_tokens=args.acc_max_tokens,
                skip_accuracy=args.skip_accuracy,
            )
            return arm_name, res
        finally:
            try:
                rc = arm_session.service.close("success", detail=f"arm {arm_name} complete")
                if hasattr(rc, "result"):
                    rc.result()
            except Exception:
                pass

    workers = max(1, min(int(args.parallel_arms), max(1, len(remaining_arms))))
    if workers == 1:
        for arm in remaining_arms:
            arm_name, arm_res = _run_one(arm)
            results["arms"][arm_name] = arm_res
            results["budget"] = budget.summary()
            results_path.write_text(json.dumps(results, indent=2))
    else:
        print(f"[step 3] Running {len(remaining_arms)} arms with parallel_arms={workers}...", flush=True)
        arm_outputs: Dict[str, Dict[str, Any]] = dict(results["arms"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, arm) for arm in remaining_arms]
            for fut in as_completed(futs):
                arm_name, arm_res = fut.result()
                arm_outputs[arm_name] = arm_res
                # Preserve canonical arm ordering in results.json
                results["arms"] = {a: arm_outputs[a] for a in args.arms if a in arm_outputs}
                results["budget"] = budget.summary()
                results_path.write_text(json.dumps(results, indent=2))

    print("\n=== GOLDILOCKS CPT SUMMARY ===", flush=True)
    print(format_summary_table(results), flush=True)
    print(f"\nBudget: {json.dumps(results['budget'])}", flush=True)

    # Generate summary plot automatically
    try:
        from exp_goldilocks.plot import plot_goldilocks_summary

        fig_path = out_dir / "goldilocks_summary.png"
        plot_goldilocks_summary(results, cache_path, fig_path)
        print(f"[plot] Saved figure to {fig_path}", flush=True)
    except Exception as exc:
        print(f"[plot] Warning: could not generate figure automatically: {exc}", flush=True)

    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_experiment(args)


if __name__ == "__main__":
    main()
