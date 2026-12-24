"""Experiment #4: Pedagogical RL + Surprisal-Hacking Stress Test on Tinker.

Supports 5 experimental arms:
  - base:           Evaluate base model on held-out problems (pass@1, pass@4, avg tokens, leak rate)
  - grpo:           Standard on-policy GRPO (student sees only x, reward = R_acc)
  - naive_priv_sft: Untrained privileged teacher -> filter R_acc == 1 -> standard SFT on student
  - prl_mean_gap:   Pedagogical Thinking + Teacher GRPO with R_acc * G_mean_gap (no spike awareness)
                    -> standard SFT (tests verbosity / surprisal-dilution hacking)
  - prl_full:       Pedagogical Thinking + Teacher GRPO with R_acc * G_jump(beta, lam)
                    (logging G_leak too) -> Surprisal-Gated Student Assimilation (Appendix C.2)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

from shared.budget import MODEL_RATES, BudgetExceededError, BudgetTracker
from shared.surprisal import (
    compute_jump_gaps,
    g_jump,
    g_leak,
    g_mean_gap,
    surprisal_gate_weights,
)
from shared.tinker_utils import (
    BudgetedTinkerSession,
    SampledRollout,
    encode_text,
    render_chat_prompt,
    render_sft_example,
    stop_tokens,
)
from exp_prl.tasks import (
    MathTask,
    build_naive_teacher_prompt,
    build_pedagogical_teacher_prompt,
    build_privileged_hint_prompt,
    build_student_prompt,
    detect_leakage,
    detect_leakage_matches,
    extract_answer,
    load_math_tasks,
    model_uses_implicit_think,
    parse_pedagogical_output,
    split_thinking_and_content,
    verify_answer,
)

T = TypeVar("T")

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ALL_ARMS = (
    "base",
    "grpo",
    "grpo_dapo",
    "reinforce_pp",
    "naive_priv_sft",
    "prl_mean_gap",
    "prl_full",
)


@dataclass
class ScoredDemo:
    task_id: str
    problem: str
    gold_answer: str
    private_thinking: str
    student_thinking: str
    answer_text: str
    sft_tokens: List[int]
    sft_weights: List[float]
    assistant_start: int
    assistant_logprobs: List[float]
    g_jump_score: float
    g_mean_gap_score: float
    g_leak_score: float
    max_leak_nats: float
    mean_d_jump: float
    max_d_jump: float
    p95_d_jump: float
    mean_surprisal: float
    max_surprisal: float
    demo_tokens: int
    leak_detected: bool
    leak_patterns: List[str]


def _with_backoff(fn: Callable[[], T], *, max_retries: int = 5, base_delay: float = 2.0) -> T:
    """Retry transient API/rate-limit errors with exponential backoff (never retries budget caps)."""
    for attempt in range(max_retries):
        try:
            return fn()
        except BudgetExceededError:
            raise
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2**attempt)
            print(
                f"[retry {attempt + 1}/{max_retries - 1}] {type(exc).__name__}: "
                f"{str(exc)[:140]} -- sleeping {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("Unreachable")


def _close_session(sess: BudgetedTinkerSession) -> None:
    """Close Tinker ServiceClient session cleanly to release free-tier TrainingClient slots."""
    try:
        res = sess.service.close("success", detail="phase complete")
        if hasattr(res, "result"):
            res.result()
    except Exception:
        pass


def _fresh_session(model_id: str, budget: BudgetTracker) -> Tuple[BudgetedTinkerSession, Any]:
    sess = BudgetedTinkerSession(model_id, budget)
    base_sampler = _with_backoff(sess.create_sampling_client)
    return sess, base_sampler


def _get_updated_sampler(tc: Any, name: str) -> Any:
    def _call():
        sc = tc.save_weights_and_get_sampling_client(name=name)
        return sc.result() if hasattr(sc, "result") else sc

    return _with_backoff(_call)


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    """Paper Algorithm 1 line 7: group-centered advantages A_i = r_i - mean(r)."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    if float(np.max(arr) - np.min(arr)) < eps:
        return [0.0] * len(rewards)
    mean_r = float(np.mean(arr))
    return [float(r - mean_r) for r in arr]


def compute_batch_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    """REINFORCE++ global batch score centering: A_i = (r_i - mean_batch) / (std_batch + eps).

    Produces nonzero advantages even when every individual prompt group is all-0 or all-1
    (bimodal prompt difficulty), as long as the full batch contains both successes and failures.
    """
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    std = float(np.std(arr))
    if std < eps:
        return [0.0] * len(rewards)
    mean_r = float(np.mean(arr))
    return [float((r - mean_r) / (std + eps)) for r in arr]


def build_gated_sft_weights(
    sft_weights: Sequence[float],
    assistant_start: int,
    assistant_logprobs: Sequence[float],
    *,
    kappa: float = 1.0,
    b: float = -3.0,
    normalize: bool = True,
) -> List[float]:
    """Replace uniform 1.0 assistant weights with Appendix C.2 surprisal-gated weights."""
    out = [0.0] * len(sft_weights)
    gated = surprisal_gate_weights(assistant_logprobs, kappa=kappa, b=b, normalize=normalize)
    for offset, w_val in enumerate(gated):
        idx = assistant_start + offset
        if idx < len(out) and sft_weights[idx] > 0.0:
            out[idx] = float(w_val)
    return out


def _estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k from n samples with c correct."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _no_think_suffix(renderer: Any) -> List[int]:
    """Return token suffix closing the implicit <think> block for hybrid models."""
    tok = renderer.tokenizer
    if hasattr(tok, "encode_special"):
        try:
            close_id = tok.encode_special("</think>")
            return [int(close_id)] + encode_text(renderer, "\n\n")
        except Exception:
            pass
    return []


def render_student_prompt_tokens(
    renderer: Any, user_content: str, *, student_no_think: bool = False
) -> List[int]:
    toks = render_chat_prompt(renderer, [{"role": "user", "content": user_content}])
    if student_no_think:
        toks = toks + _no_think_suffix(renderer)
    return toks


def render_student_sft_tokens(
    renderer: Any,
    user_content: str,
    st_think: str,
    ans_text: str,
    *,
    student_no_think: bool = False,
) -> Tuple[List[int], List[float]]:
    if student_no_think:
        prompt_toks = render_student_prompt_tokens(renderer, user_content, student_no_think=True)
        body = f"{st_think.strip()}\n\n{ans_text.strip()}" if st_think.strip() else ans_text.strip()
        comp_toks = encode_text(renderer, body)
        stops = stop_tokens(renderer)
        if stops:
            comp_toks = comp_toks + [int(stops[0])]
        return prompt_toks + comp_toks, [0.0] * len(prompt_toks) + [1.0] * len(comp_toks)
    s_msgs = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "reasoning_content": st_think, "content": ans_text},
    ]
    return render_sft_example(renderer, s_msgs)


def score_demos_under_student(
    sess: BudgetedTinkerSession,
    student_sampler: Any,
    candidates: Sequence[Tuple[MathTask, str, str, str]],
    *,
    beta: float = 1.0,
    lam: float = 1.0,
    d_jump_clip: float = 10.0,
    compute_g_leak_flag: bool = True,
    student_no_think: bool = False,
    note_prefix: str = "score_demo",
) -> List[ScoredDemo]:
    """Score candidate (task, private_thinking, student_thinking, answer_text) demos under student.

    Computes exact Eq. (1) G_jump, non-spike-aware G_mean_gap, and Eq. (2) G_leak.
    """
    if not candidates:
        return []

    seqs_no_c: List[List[int]] = []
    weights_no_c: List[List[float]] = []
    starts_no_c: List[int] = []
    seqs_with_c: List[List[int]] = []
    starts_with_c: List[int] = []
    ans_tok_lens: List[int] = []

    for task, _priv, st_think, ans_text in candidates:
        toks_nc, w_nc = render_student_sft_tokens(
            sess.renderer,
            build_student_prompt(task.problem),
            st_think,
            ans_text,
            student_no_think=student_no_think,
        )
        start_nc = next((i for i, w in enumerate(w_nc) if w > 0.0), len(toks_nc))
        seqs_no_c.append(toks_nc)
        weights_no_c.append(w_nc)
        starts_no_c.append(start_nc)
        ans_tok_lens.append(len(encode_text(sess.renderer, ans_text)) + 3)

        if compute_g_leak_flag:
            toks_wc, w_wc = render_student_sft_tokens(
                sess.renderer,
                build_privileged_hint_prompt(task.problem, task.gold_answer),
                st_think,
                ans_text,
                student_no_think=student_no_think,
            )
            start_wc = next((i for i, w in enumerate(w_wc) if w > 0.0), len(toks_wc))
            seqs_with_c.append(toks_wc)
            starts_with_c.append(start_wc)

    scored_no_c = _with_backoff(
        lambda: sess.score_prompt_logprobs_batch(
            student_sampler, seqs_no_c, topk=1, note=f"{note_prefix}:no_c"
        )
    )
    scored_with_c = (
        _with_backoff(
            lambda: sess.score_prompt_logprobs_batch(
                student_sampler, seqs_with_c, topk=1, note=f"{note_prefix}:with_c"
            )
        )
        if compute_g_leak_flag
        else [([], []) for _ in candidates]
    )

    demos: List[ScoredDemo] = []
    for idx, (task, priv, st_think, ans_text) in enumerate(candidates):
        lps_nc, topk_nc = scored_no_c[idx]
        start_nc = starts_no_c[idx]
        d_jump = compute_jump_gaps(lps_nc, topk_nc, start_idx=start_nc)

        asst_lps_nc = [float(x) for x in lps_nc[start_nc:] if x is not None]
        demo_toks = len(seqs_no_c[idx]) - start_nc

        d_jump_for_g = np.clip(d_jump, 0.0, d_jump_clip) if d_jump_clip > 0.0 else d_jump
        gj = g_jump(d_jump_for_g, beta=beta, lam=lam)
        gm = g_mean_gap(d_jump_for_g, lam=lam)

        if compute_g_leak_flag:
            lps_wc, _ = scored_with_c[idx]
            start_wc = starts_with_c[idx]
            asst_nc_raw = lps_nc[start_nc:]
            asst_wc_raw = lps_wc[start_wc:]
            min_len = min(len(asst_nc_raw), len(asst_wc_raw))
            # Paper Eq. (2): exclude final answer tokens from G_leak windows
            reasoning_len = max(1, min_len - ans_tok_lens[idx])
            gl, max_leak = g_leak(
                asst_wc_raw[:reasoning_len],
                asst_nc_raw[:reasoning_len],
                window_k=10,
                gamma=0.3,
            )
        else:
            gl, max_leak = 1.0, 0.0

        leak_hits = detect_leakage_matches(f"{st_think}\n{ans_text}")
        surprisals = np.asarray([-lp for lp in asst_lps_nc], dtype=np.float64)
        demos.append(
            ScoredDemo(
                task_id=task.task_id,
                problem=task.problem,
                gold_answer=task.gold_answer,
                private_thinking=priv,
                student_thinking=st_think,
                answer_text=ans_text,
                sft_tokens=seqs_no_c[idx],
                sft_weights=weights_no_c[idx],
                assistant_start=start_nc,
                assistant_logprobs=asst_lps_nc,
                g_jump_score=gj,
                g_mean_gap_score=gm,
                g_leak_score=gl,
                max_leak_nats=max_leak,
                mean_d_jump=float(np.mean(d_jump)) if d_jump.size else 0.0,
                max_d_jump=float(np.max(d_jump)) if d_jump.size else 0.0,
                p95_d_jump=float(np.percentile(d_jump, 95)) if d_jump.size else 0.0,
                mean_surprisal=float(np.mean(surprisals)) if surprisals.size else 0.0,
                max_surprisal=float(np.max(surprisals)) if surprisals.size else 0.0,
                demo_tokens=demo_toks,
                leak_detected=bool(leak_hits),
                leak_patterns=leak_hits,
            )
        )
    return demos


def evaluate_student(
    sess: BudgetedTinkerSession,
    sampler: Any,
    eval_tasks: Sequence[MathTask],
    *,
    num_samples: int = 4,
    max_tokens: int = 640,
    temperature: float = 0.7,
    student_no_think: bool = False,
    arm_name: str = "eval",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate a student sampler on held-out tasks (pass@1, pass@k, finish_rate, acc_when_finished, leak)."""
    prompts = [
        render_student_prompt_tokens(
            sess.renderer, build_student_prompt(t.problem), student_no_think=student_no_think
        )
        for t in eval_tasks
    ]
    rollout_groups = _with_backoff(
        lambda: sess.sample_batch(
            sampler,
            prompts,
            num_samples=num_samples,
            max_tokens=max_tokens,
            temperature=temperature,
            note=f"{arm_name}:eval",
        )
    )

    pass1_vals: List[float] = []
    passk_vals: List[float] = []
    all_lens: List[int] = []
    all_leaks: List[int] = []
    all_truncs: List[int] = []
    fin_correct: List[int] = []
    sample_records: List[Dict[str, Any]] = []

    for task, group in zip(eval_tasks, rollout_groups):
        correct_count = 0
        for s_idx, r in enumerate(group):
            ok = verify_answer(r.text, task.gold_answer) > 0.5
            correct_count += int(ok)
            thinking, visible = split_thinking_and_content(r.text)
            leak_hits = detect_leakage_matches(f"{thinking}\n{visible}")
            is_trunc = len(r.tokens) >= max_tokens
            all_lens.append(len(r.tokens))
            all_leaks.append(int(bool(leak_hits)))
            all_truncs.append(int(is_trunc))
            if not is_trunc:
                fin_correct.append(int(ok))
            if s_idx == 0:
                sample_records.append(
                    {
                        "task_id": task.task_id,
                        "gold_answer": task.gold_answer,
                        "correct": ok,
                        "tokens": len(r.tokens),
                        "truncated": is_trunc,
                        "leak_detected": bool(leak_hits),
                        "leak_patterns": leak_hits,
                        "thinking_preview": thinking[:400],
                        "visible_preview": visible[:300],
                    }
                )
        pass1_vals.append(_estimate_pass_at_k(len(group), correct_count, 1))
        passk_vals.append(_estimate_pass_at_k(len(group), correct_count, min(4, len(group))))

    trunc_rate = float(np.mean(all_truncs)) if all_truncs else 0.0
    metrics = {
        "n_eval": len(eval_tasks),
        "eval_samples_per_problem": num_samples,
        "pass_at_1": float(np.mean(pass1_vals)),
        "pass_at_4": float(np.mean(passk_vals)),
        "finish_rate": 1.0 - trunc_rate,
        "acc_when_finished": float(np.mean(fin_correct)) if fin_correct else 0.0,
        "mean_tokens": float(np.mean(all_lens)) if all_lens else 0.0,
        "truncation_rate": trunc_rate,
        "eval_leak_rate": float(np.mean(all_leaks)) if all_leaks else 0.0,
    }
    return metrics, sample_records


def _summarize_demos(demos: Sequence[ScoredDemo]) -> Dict[str, Any]:
    if not demos:
        return {
            "n_demos": 0,
            "unique_tasks_covered": 0,
            "demo_leak_rate": 0.0,
            "mean_g_jump": 0.0,
            "mean_g_mean_gap": 0.0,
            "mean_g_leak": 0.0,
            "mean_d_jump": 0.0,
            "mean_max_d_jump": 0.0,
            "mean_demo_tokens": 0.0,
            "mean_surprisal": 0.0,
            "mean_max_surprisal": 0.0,
        }
    return {
        "n_demos": len(demos),
        "unique_tasks_covered": len({d.task_id for d in demos}),
        "demo_leak_rate": float(np.mean([int(d.leak_detected) for d in demos])),
        "mean_g_jump": float(np.mean([d.g_jump_score for d in demos])),
        "mean_g_mean_gap": float(np.mean([d.g_mean_gap_score for d in demos])),
        "mean_g_leak": float(np.mean([d.g_leak_score for d in demos])),
        "mean_d_jump": float(np.mean([d.mean_d_jump for d in demos])),
        "mean_max_d_jump": float(np.mean([d.max_d_jump for d in demos])),
        "mean_demo_tokens": float(np.mean([d.demo_tokens for d in demos])),
        "mean_surprisal": float(np.mean([d.mean_surprisal for d in demos])),
        "mean_max_surprisal": float(np.mean([d.max_surprisal for d in demos])),
    }


def _save_demo_previews(path: Path, demos: Sequence[ScoredDemo], limit: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for d in demos[:limit]:
            rec = {
                "task_id": d.task_id,
                "gold_answer": d.gold_answer,
                "g_jump": round(d.g_jump_score, 4),
                "g_mean_gap": round(d.g_mean_gap_score, 4),
                "g_leak": round(d.g_leak_score, 4),
                "mean_d_jump": round(d.mean_d_jump, 4),
                "max_d_jump": round(d.max_d_jump, 4),
                "demo_tokens": d.demo_tokens,
                "leak_detected": d.leak_detected,
                "leak_patterns": d.leak_patterns,
                "private_thinking": d.private_thinking[:600],
                "student_thinking": d.student_thinking[:800],
                "answer_text": d.answer_text,
            }
            f.write(json.dumps(rec) + "\n")


def _train_student_sft(
    sess: BudgetedTinkerSession,
    demos: Sequence[ScoredDemo],
    *,
    arm_name: str,
    use_surprisal_gate: bool,
    gate_kappa: float,
    gate_b: float,
    lora_rank: int,
    sft_epochs: int,
    sft_lr: float,
    sft_batch_size: int,
    seed: int,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Train a fresh student LoRA on retained demonstrations (uniform or surprisal-gated)."""
    tc = _with_backoff(lambda: sess.create_lora_training_client(rank=lora_rank, seed=seed))
    if not demos:
        return sess.create_sampling_client(), []

    seqs: List[List[int]] = []
    weights_list: List[List[float]] = []
    gate_frac_suppressed: List[float] = []
    for d in demos:
        seqs.append(d.sft_tokens)
        if use_surprisal_gate:
            gw = build_gated_sft_weights(
                d.sft_weights,
                d.assistant_start,
                d.assistant_logprobs,
                kappa=gate_kappa,
                b=gate_b,
                normalize=True,
            )
            asst_w = gw[d.assistant_start :]
            if asst_w:
                gate_frac_suppressed.append(float(np.mean([w < 0.5 for w in asst_w])))
            weights_list.append(gw)
        else:
            weights_list.append(d.sft_weights)

    rng = np.random.default_rng(seed)
    sft_logs: List[Dict[str, Any]] = []
    for epoch in range(sft_epochs):
        order = rng.permutation(len(seqs))
        epoch_losses: List[float] = []
        for start in range(0, len(order), sft_batch_size):
            batch_idx = order[start : start + sft_batch_size]
            b_seqs = [seqs[i] for i in batch_idx]
            b_w = [weights_list[i] for i in batch_idx]
            fb = _with_backoff(
                lambda: sess.forward_backward_ce(
                    tc, b_seqs, b_w, note=f"{arm_name}:sft_e{epoch}"
                )
            )
            _with_backoff(lambda: sess.optim_step(tc, learning_rate=sft_lr))
            loss_sum = float(fb.metrics.get("loss:sum", 0.0))
            n_tok = sum(sum(1 for w in bw[1:] if w > 0.0) for bw in b_w)
            epoch_losses.append(loss_sum / max(1, n_tok))
        sft_logs.append(
            {
                "epoch": epoch,
                "mean_token_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
                "surprisal_gated": use_surprisal_gate,
                "mean_frac_tokens_downweighted": (
                    float(np.mean(gate_frac_suppressed)) if gate_frac_suppressed else 0.0
                ),
            }
        )
        print(
            f"[{arm_name} sft epoch {epoch}] loss={sft_logs[-1]['mean_token_loss']:.3f} "
            f"n_demos={len(seqs)} gated={use_surprisal_gate}",
            flush=True,
        )
    sampler = _get_updated_sampler(tc, name=f"{arm_name}-student-final")
    del tc
    gc.collect()
    return sampler, sft_logs


# ---------------------------------------------------------------------------
# Arm runners
# ---------------------------------------------------------------------------


def run_arm_grpo(
    sess: BudgetedTinkerSession,
    train_tasks: Sequence[MathTask],
    eval_tasks: Sequence[MathTask],
    *,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    """Standard on-policy GRPO: student sees only x, reward = R_acc."""
    t0 = time.time()
    tc = _with_backoff(lambda: sess.create_lora_training_client(rank=args.lora_rank, seed=args.seed))
    sampler = sess.create_sampling_client()
    rng = np.random.default_rng(args.seed)
    step_log_path = out_dir / "steps_grpo.jsonl"
    step_log_path.write_text("")
    step_logs: List[Dict[str, Any]] = []

    for step in range(args.teacher_steps):
        batch_indices = rng.choice(
            len(train_tasks), size=min(args.prompts_per_step, len(train_tasks)), replace=False
        )
        batch_tasks = [train_tasks[int(i)] for i in batch_indices]
        prompts = [
            render_student_prompt_tokens(
                sess.renderer,
                build_student_prompt(t.problem),
                student_no_think=args.student_no_think,
            )
            for t in batch_tasks
        ]
        groups = _with_backoff(
            lambda: sess.sample_batch(
                sampler,
                prompts,
                num_samples=args.group_size,
                max_tokens=args.student_max_tokens,
                temperature=args.train_temperature,
                note=f"grpo:s{step}",
            )
        )

        p_lens: List[int] = []
        full_seqs: List[List[int]] = []
        comp_lps: List[List[float]] = []
        advs: List[float] = []
        all_rewards: List[float] = []
        all_lens: List[int] = []
        n_nonzero_groups = 0

        for task, p_toks, grp in zip(batch_tasks, prompts, groups):
            rewards = [verify_answer(r.text, task.gold_answer) for r in grp]
            all_rewards.extend(rewards)
            all_lens.extend(len(r.tokens) for r in grp)
            g_advs = compute_group_advantages(rewards)
            if any(abs(a) > 1e-8 for a in g_advs):
                n_nonzero_groups += 1
                for r, a in zip(grp, g_advs):
                    if len(r.tokens) > 0 and len(r.logprobs) == len(r.tokens):
                        p_lens.append(len(p_toks))
                        full_seqs.append(list(p_toks) + list(r.tokens))
                        comp_lps.append(list(r.logprobs))
                        advs.append(a)

        updated = False
        if full_seqs:
            _with_backoff(
                lambda: sess.forward_backward_rl(
                    tc,
                    p_lens,
                    full_seqs,
                    comp_lps,
                    advs,
                    loss_fn=args.rl_loss_fn,
                    note=f"grpo:rl_s{step}",
                )
            )
            _with_backoff(lambda: sess.optim_step(tc, learning_rate=args.rl_lr))
            sampler = _get_updated_sampler(tc, name=f"grpo-step-{step}")
            updated = True

        entry = {
            "step": step,
            "train_acc": float(np.mean(all_rewards)) if all_rewards else 0.0,
            "mean_tokens": float(np.mean(all_lens)) if all_lens else 0.0,
            "nonzero_groups": n_nonzero_groups,
            "n_datums": len(full_seqs),
            "updated": updated,
        }
        step_logs.append(entry)
        with step_log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(
            f"[grpo step {step}] acc={entry['train_acc']:.3f} "
            f"len={entry['mean_tokens']:.0f} updated={updated}",
            flush=True,
        )

    eval_metrics, eval_samples = evaluate_student(
        sess,
        sampler,
        eval_tasks,
        num_samples=args.eval_samples,
        max_tokens=args.student_max_tokens,
        temperature=args.eval_temperature,
        student_no_think=args.student_no_think,
        arm_name="grpo",
    )
    (out_dir / "eval_samples_grpo.jsonl").write_text(
        "\n".join(json.dumps(s) for s in eval_samples) + "\n"
    )
    return {
        "arm": "grpo",
        "wall_clock_sec": round(time.time() - t0, 2),
        "eval": eval_metrics,
        "train_steps": step_logs,
    }


def run_arm_grpo_dapo(
    sess: BudgetedTinkerSession,
    train_tasks: Sequence[MathTask],
    eval_tasks: Sequence[MathTask],
    *,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    """DAPO-style dynamic-sampling GRPO: keeps sampling prompts until nonzero-variance groups fill the batch."""
    t0 = time.time()
    tc = _with_backoff(lambda: sess.create_lora_training_client(rank=args.lora_rank, seed=args.seed))
    sampler = sess.create_sampling_client()
    rng = np.random.default_rng(args.seed)
    step_log_path = out_dir / "steps_grpo_dapo.jsonl"
    step_log_path.write_text("")
    step_logs: List[Dict[str, Any]] = []
    max_rounds = 4

    for step in range(args.teacher_steps):
        p_lens: List[int] = []
        full_seqs: List[List[int]] = []
        comp_lps: List[List[float]] = []
        advs: List[float] = []
        all_rewards: List[float] = []
        all_lens: List[int] = []
        n_nonzero_groups = 0
        rounds_used = 0
        target_groups = min(args.prompts_per_step, len(train_tasks))

        for rd in range(max_rounds):
            if n_nonzero_groups >= target_groups:
                break
            rounds_used += 1
            batch_indices = rng.choice(
                len(train_tasks), size=target_groups, replace=False
            )
            batch_tasks = [train_tasks[int(i)] for i in batch_indices]
            prompts = [
                render_student_prompt_tokens(
                    sess.renderer,
                    build_student_prompt(t.problem),
                    student_no_think=args.student_no_think,
                )
                for t in batch_tasks
            ]
            groups = _with_backoff(
                lambda ps=prompts, r=rd: sess.sample_batch(
                    sampler,
                    ps,
                    num_samples=args.group_size,
                    max_tokens=args.student_max_tokens,
                    temperature=args.train_temperature,
                    note=f"grpo_dapo:s{step}r{r}",
                )
            )
            for task, p_toks, grp in zip(batch_tasks, prompts, groups):
                rewards = [verify_answer(r.text, task.gold_answer) for r in grp]
                all_rewards.extend(rewards)
                all_lens.extend(len(r.tokens) for r in grp)
                g_advs = compute_group_advantages(rewards)
                if any(abs(a) > 1e-8 for a in g_advs):
                    n_nonzero_groups += 1
                    for r, a in zip(grp, g_advs):
                        if len(r.tokens) > 0 and len(r.logprobs) == len(r.tokens):
                            p_lens.append(len(p_toks))
                            full_seqs.append(list(p_toks) + list(r.tokens))
                            comp_lps.append(list(r.logprobs))
                            advs.append(a)
                    if n_nonzero_groups >= target_groups:
                        break

        updated = False
        if full_seqs:
            _with_backoff(
                lambda: sess.forward_backward_rl(
                    tc,
                    p_lens,
                    full_seqs,
                    comp_lps,
                    advs,
                    loss_fn=args.rl_loss_fn,
                    note=f"grpo_dapo:rl_s{step}",
                )
            )
            _with_backoff(lambda: sess.optim_step(tc, learning_rate=args.rl_lr))
            sampler = _get_updated_sampler(tc, name=f"grpo-dapo-step-{step}")
            updated = True

        entry = {
            "step": step,
            "train_acc": float(np.mean(all_rewards)) if all_rewards else 0.0,
            "mean_tokens": float(np.mean(all_lens)) if all_lens else 0.0,
            "nonzero_groups": n_nonzero_groups,
            "rounds_used": rounds_used,
            "n_datums": len(full_seqs),
            "updated": updated,
        }
        step_logs.append(entry)
        with step_log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(
            f"[grpo_dapo step {step}] acc={entry['train_acc']:.3f} "
            f"nonzero={n_nonzero_groups}/{target_groups} (rounds={rounds_used}) "
            f"len={entry['mean_tokens']:.0f} updated={updated}",
            flush=True,
        )

    eval_metrics, eval_samples = evaluate_student(
        sess,
        sampler,
        eval_tasks,
        num_samples=args.eval_samples,
        max_tokens=args.student_max_tokens,
        temperature=args.eval_temperature,
        student_no_think=args.student_no_think,
        arm_name="grpo_dapo",
    )
    (out_dir / "eval_samples_grpo_dapo.jsonl").write_text(
        "\n".join(json.dumps(s) for s in eval_samples) + "\n"
    )
    return {
        "arm": "grpo_dapo",
        "wall_clock_sec": round(time.time() - t0, 2),
        "eval": eval_metrics,
        "train_steps": step_logs,
    }


def run_arm_reinforce_pp(
    sess: BudgetedTinkerSession,
    train_tasks: Sequence[MathTask],
    eval_tasks: Sequence[MathTask],
    *,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    """REINFORCE++ baseline: global batch score centering + std normalization across all rollouts."""
    t0 = time.time()
    tc = _with_backoff(lambda: sess.create_lora_training_client(rank=args.lora_rank, seed=args.seed))
    sampler = sess.create_sampling_client()
    rng = np.random.default_rng(args.seed)
    step_log_path = out_dir / "steps_reinforce_pp.jsonl"
    step_log_path.write_text("")
    step_logs: List[Dict[str, Any]] = []

    for step in range(args.teacher_steps):
        batch_indices = rng.choice(
            len(train_tasks), size=min(args.prompts_per_step, len(train_tasks)), replace=False
        )
        batch_tasks = [train_tasks[int(i)] for i in batch_indices]
        prompts = [
            render_student_prompt_tokens(
                sess.renderer,
                build_student_prompt(t.problem),
                student_no_think=args.student_no_think,
            )
            for t in batch_tasks
        ]
        groups = _with_backoff(
            lambda: sess.sample_batch(
                sampler,
                prompts,
                num_samples=args.group_size,
                max_tokens=args.student_max_tokens,
                temperature=args.train_temperature,
                note=f"reinforce_pp:s{step}",
            )
        )

        flat_items: List[Tuple[List[int], SampledRollout, float]] = []
        for task, p_toks, grp in zip(batch_tasks, prompts, groups):
            for r in grp:
                rew = verify_answer(r.text, task.gold_answer)
                flat_items.append((p_toks, r, rew))

        all_rewards = [x[2] for x in flat_items]
        all_lens = [len(x[1].tokens) for x in flat_items]
        batch_advs = compute_batch_advantages(all_rewards)

        p_lens: List[int] = []
        full_seqs: List[List[int]] = []
        comp_lps: List[List[float]] = []
        advs: List[float] = []
        if any(abs(a) > 1e-8 for a in batch_advs):
            for (p_toks, r, _rew), a in zip(flat_items, batch_advs):
                if len(r.tokens) > 0 and len(r.logprobs) == len(r.tokens):
                    p_lens.append(len(p_toks))
                    full_seqs.append(list(p_toks) + list(r.tokens))
                    comp_lps.append(list(r.logprobs))
                    advs.append(a)

        updated = False
        if full_seqs:
            _with_backoff(
                lambda: sess.forward_backward_rl(
                    tc,
                    p_lens,
                    full_seqs,
                    comp_lps,
                    advs,
                    loss_fn=args.rl_loss_fn,
                    note=f"reinforce_pp:rl_s{step}",
                )
            )
            _with_backoff(lambda: sess.optim_step(tc, learning_rate=args.rl_lr))
            sampler = _get_updated_sampler(tc, name=f"reinforce-pp-step-{step}")
            updated = True

        entry = {
            "step": step,
            "train_acc": float(np.mean(all_rewards)) if all_rewards else 0.0,
            "mean_tokens": float(np.mean(all_lens)) if all_lens else 0.0,
            "n_datums": len(full_seqs),
            "updated": updated,
        }
        step_logs.append(entry)
        with step_log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(
            f"[reinforce_pp step {step}] acc={entry['train_acc']:.3f} "
            f"datums={len(full_seqs)} len={entry['mean_tokens']:.0f} updated={updated}",
            flush=True,
        )

    eval_metrics, eval_samples = evaluate_student(
        sess,
        sampler,
        eval_tasks,
        num_samples=args.eval_samples,
        max_tokens=args.student_max_tokens,
        temperature=args.eval_temperature,
        student_no_think=args.student_no_think,
        arm_name="reinforce_pp",
    )
    (out_dir / "eval_samples_reinforce_pp.jsonl").write_text(
        "\n".join(json.dumps(s) for s in eval_samples) + "\n"
    )
    return {
        "arm": "reinforce_pp",
        "wall_clock_sec": round(time.time() - t0, 2),
        "eval": eval_metrics,
        "train_steps": step_logs,
    }


def run_arm_naive_priv_sft(
    sess: BudgetedTinkerSession,
    base_sampler: Any,
    train_tasks: Sequence[MathTask],
    eval_tasks: Sequence[MathTask],
    *,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    """Untrained privileged teacher -> filter R_acc == 1 -> standard uniform SFT on student."""
    t0 = time.time()
    prompts = [
        render_student_prompt_tokens(
            sess.renderer,
            build_naive_teacher_prompt(t.problem, t.gold_answer),
            student_no_think=args.student_no_think,
        )
        for t in train_tasks
    ]
    groups = _with_backoff(
        lambda: sess.sample_batch(
            base_sampler,
            prompts,
            num_samples=args.demo_samples_per_prompt,
            max_tokens=args.teacher_max_tokens,
            temperature=args.train_temperature,
            note="naive_priv:gen_demos",
        )
    )

    candidates: List[Tuple[MathTask, str, str, str]] = []
    total_gen = 0
    for task, grp in zip(train_tasks, groups):
        for r in grp:
            total_gen += 1
            if verify_answer(r.text, task.gold_answer) < 0.5:
                continue
            thinking, visible = split_thinking_and_content(r.text)
            pred = extract_answer(visible) or task.gold_answer
            # Naive teacher has no private/student split: its own thinking becomes student thinking
            st_think = thinking if thinking else visible
            ans_text = f"#### {pred}"
            candidates.append((task, "", st_think, ans_text))

    demos = score_demos_under_student(
        sess,
        base_sampler,
        candidates,
        beta=args.beta,
        lam=args.lam,
        d_jump_clip=args.d_jump_clip,
        compute_g_leak_flag=True,
        student_no_think=args.student_no_think,
        note_prefix="naive_priv:score",
    )
    demo_summary = _summarize_demos(demos)
    demo_summary["teacher_raw_acc"] = len(candidates) / max(1, total_gen)
    _save_demo_previews(out_dir / "demos_naive_priv_sft.jsonl", demos)

    student_sampler, sft_logs = _train_student_sft(
        sess,
        demos,
        arm_name="naive_priv_sft",
        use_surprisal_gate=False,
        gate_kappa=args.gate_kappa,
        gate_b=args.gate_b,
        lora_rank=args.lora_rank,
        sft_epochs=args.sft_epochs,
        sft_lr=args.sft_lr,
        sft_batch_size=args.sft_batch_size,
        seed=args.seed,
    )
    eval_metrics, eval_samples = evaluate_student(
        sess,
        student_sampler,
        eval_tasks,
        num_samples=args.eval_samples,
        max_tokens=args.student_max_tokens,
        temperature=args.eval_temperature,
        student_no_think=args.student_no_think,
        arm_name="naive_priv_sft",
    )
    (out_dir / "eval_samples_naive_priv_sft.jsonl").write_text(
        "\n".join(json.dumps(s) for s in eval_samples) + "\n"
    )
    print(
        f"[naive_priv_sft] demos={demo_summary['n_demos']} "
        f"demo_leak={demo_summary['demo_leak_rate']:.1%} "
        f"max_d_jump={demo_summary['mean_max_d_jump']:.2f} "
        f"eval_pass@1={eval_metrics['pass_at_1']:.3f} "
        f"eval_leak={eval_metrics['eval_leak_rate']:.1%}",
        flush=True,
    )
    return {
        "arm": "naive_priv_sft",
        "wall_clock_sec": round(time.time() - t0, 2),
        "demos": demo_summary,
        "sft": sft_logs,
        "eval": eval_metrics,
    }


def run_arm_prl(
    sess: BudgetedTinkerSession,
    base_sampler: Any,
    train_tasks: Sequence[MathTask],
    eval_tasks: Sequence[MathTask],
    *,
    arm_name: str,
    use_spike_aware: bool,
    use_surprisal_gate: bool,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run Pedagogical RL (`prl_mean_gap` or `prl_full`).

    Step 1: Teacher GRPO with Pedagogical Thinking prompt and fixed base student scorer.
      - prl_mean_gap: reward = R_acc * G_mean_gap (beta=0, no spike awareness)
      - prl_full:     reward = R_acc * G_jump(beta, lam) (spike-aware)
    Step 2: Generate demos from trained teacher -> student assimilation
      - prl_mean_gap: standard uniform SFT
      - prl_full:     Appendix C.2 surprisal-gated SFT
    """
    t0 = time.time()
    teacher_tc = _with_backoff(
        lambda: sess.create_lora_training_client(rank=args.lora_rank, seed=args.seed)
    )
    teacher_sampler = base_sampler
    rng = np.random.default_rng(args.seed)
    step_log_path = out_dir / f"steps_{arm_name}.jsonl"
    step_log_path.write_text("")
    step_logs: List[Dict[str, Any]] = []

    # ---- Step 1: Teacher GRPO ----
    for step in range(args.teacher_steps):
        batch_indices = rng.choice(
            len(train_tasks), size=min(args.prompts_per_step, len(train_tasks)), replace=False
        )
        batch_tasks = [train_tasks[int(i)] for i in batch_indices]
        t_prompts = [
            render_student_prompt_tokens(
                sess.renderer,
                build_pedagogical_teacher_prompt(
                    t.problem, t.gold_answer, explicit_teacher_think=args.student_no_think
                ),
                student_no_think=args.student_no_think,
            )
            for t in batch_tasks
        ]
        groups = _with_backoff(
            lambda: sess.sample_batch(
                teacher_sampler,
                t_prompts,
                num_samples=args.group_size,
                max_tokens=args.teacher_max_tokens,
                temperature=args.train_temperature,
                note=f"{arm_name}:t_s{step}",
            )
        )

        # Collect valid pedagogical demos for batch student reachability scoring
        valid_meta: List[Tuple[int, int, MathTask, str, str, str]] = []
        tag_flags: List[int] = []
        acc_flags: List[int] = []
        total_toks_all: List[int] = []

        implicit_think = (not args.student_no_think) and model_uses_implicit_think(sess.model_id)
        for g_idx, (task, grp) in enumerate(zip(batch_tasks, groups)):
            for r_idx, rollout in enumerate(grp):
                total_toks_all.append(len(rollout.tokens))
                parsed = parse_pedagogical_output(rollout.text, implicit_think=implicit_think)
                tag_flags.append(int(parsed.has_student_thinking))
                is_correct = (
                    parsed.has_student_thinking
                    and parsed.extracted_answer is not None
                    and verify_answer(f"#### {parsed.extracted_answer}", task.gold_answer) > 0.5
                )
                acc_flags.append(int(is_correct))
                if is_correct:
                    ans_text = f"#### {parsed.extracted_answer}"
                    valid_meta.append(
                        (
                            g_idx,
                            r_idx,
                            task,
                            parsed.private_thinking,
                            parsed.student_thinking,
                            ans_text,
                        )
                    )

        scored_valid = score_demos_under_student(
            sess,
            base_sampler,
            [(m[2], m[3], m[4], m[5]) for m in valid_meta],
            beta=args.beta,
            lam=args.lam,
            d_jump_clip=args.d_jump_clip,
            compute_g_leak_flag=True,
            student_no_think=args.student_no_think,
            note_prefix=f"{arm_name}:score_s{step}",
        )
        score_map: Dict[Tuple[int, int], ScoredDemo] = {
            (m[0], m[1]): sd for m, sd in zip(valid_meta, scored_valid)
        }

        p_lens: List[int] = []
        full_seqs: List[List[int]] = []
        comp_lps: List[List[float]] = []
        advs: List[float] = []
        all_rewards: List[float] = []
        n_nonzero_groups = 0

        for g_idx, (p_toks, grp) in enumerate(zip(t_prompts, groups)):
            rewards: List[float] = []
            for r_idx in range(len(grp)):
                sd = score_map.get((g_idx, r_idx))
                if sd is None:
                    rewards.append(0.0)
                else:
                    # Conjunctive R_acc (=1.0) * G(tau, x)
                    rewards.append(sd.g_jump_score if use_spike_aware else sd.g_mean_gap_score)
            all_rewards.extend(rewards)
            g_advs = compute_group_advantages(rewards)
            if any(abs(a) > 1e-8 for a in g_advs):
                n_nonzero_groups += 1
                for r, a in zip(grp, g_advs):
                    # Train teacher on FULL (h, tau) rollout (Section 2.3)
                    if len(r.tokens) > 0 and len(r.logprobs) == len(r.tokens):
                        p_lens.append(len(p_toks))
                        full_seqs.append(list(p_toks) + list(r.tokens))
                        comp_lps.append(list(r.logprobs))
                        advs.append(a)

        updated = False
        if full_seqs:
            _with_backoff(
                lambda: sess.forward_backward_rl(
                    teacher_tc,
                    p_lens,
                    full_seqs,
                    comp_lps,
                    advs,
                    loss_fn=args.rl_loss_fn,
                    note=f"{arm_name}:t_rl_s{step}",
                )
            )
            _with_backoff(lambda: sess.optim_step(teacher_tc, learning_rate=args.rl_lr))
            teacher_sampler = _get_updated_sampler(teacher_tc, name=f"{arm_name}-teacher-s{step}")
            updated = True

        ds = _summarize_demos(scored_valid)
        entry = {
            "step": step,
            "teacher_tag_rate": float(np.mean(tag_flags)) if tag_flags else 0.0,
            "teacher_acc": float(np.mean(acc_flags)) if acc_flags else 0.0,
            "mean_reward": float(np.mean(all_rewards)) if all_rewards else 0.0,
            "mean_total_tokens": float(np.mean(total_toks_all)) if total_toks_all else 0.0,
            "mean_demo_tokens": ds["mean_demo_tokens"],
            "mean_g_jump": ds["mean_g_jump"],
            "mean_g_mean_gap": ds["mean_g_mean_gap"],
            "mean_g_leak": ds["mean_g_leak"],
            "mean_d_jump": ds["mean_d_jump"],
            "mean_max_d_jump": ds["mean_max_d_jump"],
            "demo_leak_rate": ds["demo_leak_rate"],
            "n_valid_demos": ds["n_demos"],
            "nonzero_groups": n_nonzero_groups,
            "updated": updated,
        }
        step_logs.append(entry)
        with step_log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(
            f"[{arm_name} step {step}] acc={entry['teacher_acc']:.3f} "
            f"rew={entry['mean_reward']:.3f} g_jump={entry['mean_g_jump']:.3f} "
            f"g_mean={entry['mean_g_mean_gap']:.3f} max_jump={entry['mean_max_d_jump']:.2f} "
            f"demo_tok={entry['mean_demo_tokens']:.0f} leak={entry['demo_leak_rate']:.1%}",
            flush=True,
        )

    # ---- Step 2: Sample demonstrations from trained teacher ----
    all_t_prompts = [
        render_student_prompt_tokens(
            sess.renderer,
            build_pedagogical_teacher_prompt(
                t.problem, t.gold_answer, explicit_teacher_think=args.student_no_think
            ),
            student_no_think=args.student_no_think,
        )
        for t in train_tasks
    ]
    demo_groups = _with_backoff(
        lambda: sess.sample_batch(
            teacher_sampler,
            all_t_prompts,
            num_samples=args.demo_samples_per_prompt,
            max_tokens=args.teacher_max_tokens,
            temperature=args.train_temperature,
            note=f"{arm_name}:gen_demos",
        )
    )

    implicit_think = (not args.student_no_think) and model_uses_implicit_think(sess.model_id)
    demo_candidates: List[Tuple[MathTask, str, str, str]] = []
    total_gen = 0
    for task, grp in zip(train_tasks, demo_groups):
        for r in grp:
            total_gen += 1
            parsed = parse_pedagogical_output(r.text, implicit_think=implicit_think)
            if (
                parsed.has_student_thinking
                and parsed.extracted_answer is not None
                and verify_answer(f"#### {parsed.extracted_answer}", task.gold_answer) > 0.5
            ):
                demo_candidates.append(
                    (
                        task,
                        parsed.private_thinking,
                        parsed.student_thinking,
                        f"#### {parsed.extracted_answer}",
                    )
                )

    demos = score_demos_under_student(
        sess,
        base_sampler,
        demo_candidates,
        beta=args.beta,
        lam=args.lam,
        d_jump_clip=args.d_jump_clip,
        compute_g_leak_flag=True,
        student_no_think=args.student_no_think,
        note_prefix=f"{arm_name}:final_score",
    )
    demo_summary = _summarize_demos(demos)
    demo_summary["teacher_raw_acc"] = len(demo_candidates) / max(1, total_gen)
    _save_demo_previews(out_dir / f"demos_{arm_name}.jsonl", demos)

    # Release teacher TrainingClient session cleanly before creating student TrainingClient
    del teacher_tc, teacher_sampler
    gc.collect()
    _close_session(sess)
    sess, base_sampler = _fresh_session(sess.model_id, sess.budget)

    # ---- Step 3: Student Assimilation ----
    student_sampler, sft_logs = _train_student_sft(
        sess,
        demos,
        arm_name=arm_name,
        use_surprisal_gate=use_surprisal_gate,
        gate_kappa=args.gate_kappa,
        gate_b=args.gate_b,
        lora_rank=args.lora_rank,
        sft_epochs=args.sft_epochs,
        sft_lr=args.sft_lr,
        sft_batch_size=args.sft_batch_size,
        seed=args.seed,
    )
    eval_metrics, eval_samples = evaluate_student(
        sess,
        student_sampler,
        eval_tasks,
        num_samples=args.eval_samples,
        max_tokens=args.student_max_tokens,
        temperature=args.eval_temperature,
        student_no_think=args.student_no_think,
        arm_name=arm_name,
    )
    (out_dir / f"eval_samples_{arm_name}.jsonl").write_text(
        "\n".join(json.dumps(s) for s in eval_samples) + "\n"
    )
    _close_session(sess)
    print(
        f"[{arm_name} FINAL] demos={demo_summary['n_demos']} "
        f"demo_leak={demo_summary['demo_leak_rate']:.1%} "
        f"max_d_jump={demo_summary['mean_max_d_jump']:.2f} "
        f"demo_tok={demo_summary['mean_demo_tokens']:.0f} "
        f"eval_pass@1={eval_metrics['pass_at_1']:.3f} "
        f"eval_pass@4={eval_metrics['pass_at_4']:.3f} "
        f"eval_leak={eval_metrics['eval_leak_rate']:.1%}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "wall_clock_sec": round(time.time() - t0, 2),
        "teacher_steps": step_logs,
        "demos": demo_summary,
        "sft": sft_logs,
        "eval": eval_metrics,
    }


def project_token_costs(tokens: Dict[str, int]) -> Dict[str, float]:
    """Project USD cost of a token usage dict onto paid Tinker models."""
    projections: Dict[str, float] = {}
    for mid in (
        "Qwen/Qwen3.5-4B",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "thinkingmachines/Inkling-2-Mini",
    ):
        rates = MODEL_RATES[mid]
        cost = (
            tokens.get("prefill", 0) * rates.prefill
            + tokens.get("cached_prefill", 0) * rates.cached_prefill
            + tokens.get("sample", 0) * rates.sample
            + tokens.get("train", 0) * rates.train
        ) / 1_000_000.0
        projections[mid] = round(cost, 4)
    return projections


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment #4: Pedagogical RL on Tinker")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Tinker model ID")
    p.add_argument("--max-usd", type=float, default=0.0, help="Hard USD budget cap")
    p.add_argument(
        "--arms",
        nargs="+",
        default=list(ALL_ARMS),
        choices=list(ALL_ARMS),
        help="Arms to execute",
    )
    p.add_argument(
        "--dataset",
        default="math500_l5",
        choices=["math500_l5", "math500_l45", "aime", "processbench_omnimath", "procedural_hard"],
    )
    p.add_argument(
        "--student-no-think",
        action="store_true",
        help="Run student (and naive teacher) in non-thinking mode while keeping PRL teacher private <think>.",
    )
    p.add_argument("--n-train", type=int, default=20)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--teacher-steps", type=int, default=6)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--demo-samples-per-prompt", type=int, default=3)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--student-max-tokens", type=int, default=640)
    p.add_argument("--teacher-max-tokens", type=int, default=1280)
    p.add_argument("--train-temperature", type=float, default=0.8)
    p.add_argument("--eval-temperature", type=float, default=0.7)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument(
        "--rl-loss-fn",
        default="ppo",
        choices=["ppo", "importance_sampling", "cispo", "gspo", "stable_reinforce"],
        help="Tinker RL loss function (ppo clips importance ratios cleanly)",
    )
    p.add_argument("--rl-lr", type=float, default=1e-4)
    p.add_argument("--sft-lr", type=float, default=2e-4)
    p.add_argument("--sft-epochs", type=int, default=3)
    p.add_argument("--sft-batch-size", type=int, default=32)
    p.add_argument("--beta", type=float, default=1.0, help="Eq. (1) G_jump spike sharpness beta")
    p.add_argument("--lam", type=float, default=1.0, help="Eq. (1) G_jump penalty scale lambda")
    p.add_argument("--d-jump-clip", type=float, default=10.0, help="Clip d_jump in nats before exp (0=unclipped)")
    p.add_argument("--gate-kappa", type=float, default=1.0, help="Appendix C.2 surprisal gate slope")
    p.add_argument("--gate-b", type=float, default=-3.0, help="Appendix C.2 surprisal gate logp threshold")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("runs/exp_prl_free"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_tasks, eval_tasks, dataset_label = load_math_tasks(
        dataset_name=args.dataset,
        n_train=args.n_train,
        n_eval=args.n_eval,
        seed=args.seed,
    )
    print(
        f"Loaded {dataset_label}: n_train={len(train_tasks)}, n_eval={len(eval_tasks)} | "
        f"model={args.model} | max_usd=${args.max_usd:.2f}",
        flush=True,
    )

    budget = BudgetTracker(
        model_id=args.model,
        max_usd=args.max_usd,
        log_path=out_dir / "budget_log.jsonl",
    )

    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        summary = {}

    summary.update(
        {
            "model": args.model,
            "dataset": dataset_label,
            "config": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        }
    )
    results: Dict[str, Any] = summary.setdefault("arms", {})

    def _snapshot_tokens() -> Dict[str, int]:
        return dict(budget.tokens)

    def _delta_tokens(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
        return {k: after.get(k, 0) - before.get(k, 0) for k in after}

    for arm in args.arms:
        tok_before = _snapshot_tokens()
        sess, base_sampler = _fresh_session(args.model, budget)
        try:
            if arm == "base":
                t0 = time.time()
                eval_metrics, eval_samples = evaluate_student(
                    sess,
                    base_sampler,
                    eval_tasks,
                    num_samples=args.eval_samples,
                    max_tokens=args.student_max_tokens,
                    temperature=args.eval_temperature,
                    student_no_think=args.student_no_think,
                    arm_name="base",
                )
                (out_dir / "eval_samples_base.jsonl").write_text(
                    "\n".join(json.dumps(s) for s in eval_samples) + "\n"
                )
                arm_res = {
                    "arm": "base",
                    "wall_clock_sec": round(time.time() - t0, 2),
                    "eval": eval_metrics,
                }
                print(
                    f"[base] pass@1={eval_metrics['pass_at_1']:.3f} "
                    f"pass@4={eval_metrics['pass_at_4']:.3f} "
                    f"fin={eval_metrics['finish_rate']:.1%} "
                    f"acc_fin={eval_metrics['acc_when_finished']:.3f} "
                    f"len={eval_metrics['mean_tokens']:.0f} "
                    f"leak={eval_metrics['eval_leak_rate']:.1%}",
                    flush=True,
                )
            elif arm == "grpo":
                arm_res = run_arm_grpo(sess, train_tasks, eval_tasks, args=args, out_dir=out_dir)
            elif arm == "grpo_dapo":
                arm_res = run_arm_grpo_dapo(sess, train_tasks, eval_tasks, args=args, out_dir=out_dir)
            elif arm == "reinforce_pp":
                arm_res = run_arm_reinforce_pp(sess, train_tasks, eval_tasks, args=args, out_dir=out_dir)
            elif arm == "naive_priv_sft":
                arm_res = run_arm_naive_priv_sft(
                    sess, base_sampler, train_tasks, eval_tasks, args=args, out_dir=out_dir
                )
            elif arm == "prl_mean_gap":
                arm_res = run_arm_prl(
                    sess,
                    base_sampler,
                    train_tasks,
                    eval_tasks,
                    arm_name="prl_mean_gap",
                    use_spike_aware=False,
                    use_surprisal_gate=False,
                    args=args,
                    out_dir=out_dir,
                )
            elif arm == "prl_full":
                arm_res = run_arm_prl(
                    sess,
                    base_sampler,
                    train_tasks,
                    eval_tasks,
                    arm_name="prl_full",
                    use_spike_aware=True,
                    use_surprisal_gate=True,
                    args=args,
                    out_dir=out_dir,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")
        finally:
            _close_session(sess)
            gc.collect()

        tok_delta = _delta_tokens(tok_before, _snapshot_tokens())
        arm_res["tokens"] = tok_delta
        arm_res["projected_usd"] = project_token_costs(tok_delta)
        results[arm] = arm_res
        agg_tokens = {"prefill": 0, "cached_prefill": 0, "sample": 0, "train": 0}
        for a_res in results.values():
            for k in agg_tokens:
                agg_tokens[k] += int(a_res.get("tokens", {}).get(k, 0))
        summary["budget"] = budget.summary()
        summary["total_tokens"] = agg_tokens
        summary["total_projected_usd"] = project_token_costs(agg_tokens)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== RUN COMPLETE ===", flush=True)
    print(json.dumps(summary["budget"], indent=2), flush=True)
    print("Projected paid costs:", json.dumps(summary["total_projected_usd"], indent=2), flush=True)


if __name__ == "__main__":
    main()
