"""Exact Pedagogical RL reachability metrics and surprisal-gating weight functions.

Implements Equations (1), (2), and Appendix C.2 of:
"Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information"
(Chakraborty, Ziems, Huang, Jiang, Bedi, Khattab — MIT OASYS Lab)
plus Goldilocks / RHO-1 token-weighting schemes for mid-training ablations.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def _logsumexp(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def compute_jump_gaps(
    prompt_logprobs: Sequence[Optional[float]],
    topk_prompt_logprobs: Sequence[Optional[Sequence[Tuple[int, float]]]],
    start_idx: int,
    end_idx: Optional[int] = None,
) -> np.ndarray:
    """Compute d_t^jump = log pi_S(a_t^max | x, tau_<t) - log pi_S(tau_t | x, tau_<t).

    Clips small negative floating-point noise at 0.0.
    """
    end = len(prompt_logprobs) if end_idx is None else min(end_idx, len(prompt_logprobs))
    gaps = []
    for i in range(max(1, start_idx), end):
        lp = prompt_logprobs[i]
        topk = topk_prompt_logprobs[i]
        if lp is None or not topk:
            continue
        max_lp = max(score for _, score in topk)
        gaps.append(max(0.0, float(max_lp) - float(lp)))
    return np.asarray(gaps, dtype=np.float64)


def g_jump(
    d_jump: np.ndarray,
    beta: float = 0.5,
    lam: float = 1.0,
) -> float:
    """Eq. (1): G_jump(tau, x) = exp(-(lam / beta) * log((1/T) * sum_t exp(beta * d_t^jump))).

    As beta -> 0, approaches exp(-lam * mean(d_jump)).
    As beta -> inf, approaches exp(-lam * max(d_jump)).
    """
    arr = np.asarray(d_jump, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if beta <= 1e-8:
        penalty = float(np.mean(arr))
    else:
        lse = _logsumexp(beta * arr)
        penalty = (lse - np.log(arr.size)) / beta
    return float(np.exp(-lam * penalty))


def g_mean_gap(d_jump: np.ndarray, lam: float = 1.0) -> float:
    """Non-spike-aware baseline: exp(-lam * mean(d_jump))."""
    return g_jump(d_jump, beta=0.0, lam=lam)


def g_leak(
    logp_with_c: Sequence[Optional[float]],
    logp_without_c: Sequence[Optional[float]],
    window_k: int = 10,
    gamma: float = 0.3,
    clip_max: float = 10.0,
) -> Tuple[float, float]:
    """Eq. (2): G_leak(tau, x; c) = exp(-gamma * clip_[0, clip_max](max_w mean_{t in w} d_t^leak)).

    Returns (g_leak_score, max_window_leak_nats).
    """
    diffs = []
    for lp_c, lp_nc in zip(logp_with_c, logp_without_c):
        if lp_c is None or lp_nc is None:
            continue
        diffs.append(float(lp_c) - float(lp_nc))
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    k = min(window_k, arr.size)
    csum = np.concatenate([[0.0], np.cumsum(arr)])
    win_means = (csum[k:] - csum[:-k]) / float(k)
    max_win = float(np.max(win_means))
    clipped = float(np.clip(max_win, 0.0, clip_max))
    return float(np.exp(-gamma * clipped)), max_win


def surprisal_gate_weights(
    logprobs: Sequence[float],
    kappa: float = 1.0,
    b: float = -3.0,
    normalize: bool = True,
) -> np.ndarray:
    """Appendix C.2: w_t = sigmoid(kappa * (log pi_S(tau_t | x, tau_<t) - b)).

    Note: b is in log-prob space (negative, e.g. b = -3.0 corresponds to surprisal 3.0 nats).
    High-probability (easy/reachable) tokens get weight ~1; high-surprisal spikes get ~0.
    If normalize=True, rescales weights so mean(w_t) == 1.0 (preserving effective LR scale
    matching Tinker's sum/mean loss conventions).
    """
    lp = np.asarray(logprobs, dtype=np.float64)
    if lp.size == 0:
        return np.asarray([], dtype=np.float64)
    z = np.clip(kappa * (lp - b), -40.0, 40.0)
    w = 1.0 / (1.0 + np.exp(-z))
    if normalize:
        s = float(np.sum(w))
        if s > 1e-12:
            w = w * (lp.size / s)
    return w


def midtraining_token_weights(
    surprisals: Sequence[float],
    mode: str,
    *,
    ref_surprisals: Optional[Sequence[float]] = None,
    keep_frac: float = 0.6,
    low_nats: float = 0.5,
    high_nats: float = 3.5,
    kappa: float = 2.0,
    normalize_mean_one: bool = True,
) -> np.ndarray:
    """Compute per-token loss weights for mid-training / CPT surprisal ablations.

    Modes:
      - 'uniform': all 1.0 (standard CPT)
      - 'hard_top': RHO-1-style hard-token mining (top `keep_frac` highest surprisal tokens)
      - 'excess_rho1': RHO-1 excess loss (top `keep_frac` of s_student - s_ref)
      - 'pedagogical_low': PRL-style spike suppression: sigmoid(kappa * (high_nats - s_t))
      - 'goldilocks_band': double-sigmoid bandpass suppressing both trivial (s_t < low_nats)
                           and unreachable spike (s_t > high_nats) tokens
      - 'goldilocks_quantile': keep middle `keep_frac` quantile band (e.g. 20th-80th pct)
    """
    s = np.asarray(surprisals, dtype=np.float64)
    n = s.size
    if n == 0:
        return np.asarray([], dtype=np.float64)

    if mode == "uniform":
        w = np.ones(n, dtype=np.float64)
    elif mode == "hard_top":
        thresh = float(np.quantile(s, 1.0 - keep_frac))
        w = (s >= thresh).astype(np.float64)
    elif mode == "excess_rho1":
        if ref_surprisals is None:
            raise ValueError("excess_rho1 requires ref_surprisals")
        excess = s - np.asarray(ref_surprisals, dtype=np.float64)
        thresh = float(np.quantile(excess, 1.0 - keep_frac))
        w = (excess >= thresh).astype(np.float64)
    elif mode == "pedagogical_low":
        z = np.clip(kappa * (high_nats - s), -40.0, 40.0)
        w = 1.0 / (1.0 + np.exp(-z))
    elif mode == "goldilocks_band":
        z_low = np.clip(kappa * (s - low_nats), -40.0, 40.0)
        z_high = np.clip(kappa * (high_nats - s), -40.0, 40.0)
        w = (1.0 / (1.0 + np.exp(-z_low))) * (1.0 / (1.0 + np.exp(-z_high)))
    elif mode == "goldilocks_quantile":
        margin = (1.0 - keep_frac) / 2.0
        lo = float(np.quantile(s, margin))
        hi = float(np.quantile(s, 1.0 - margin))
        w = ((s >= lo) & (s <= hi)).astype(np.float64)
    else:
        raise ValueError(f"Unknown weighting mode: {mode!r}")

    if normalize_mean_one:
        total = float(np.sum(w))
        if total > 1e-12:
            w = w * (n / total)
    return w
