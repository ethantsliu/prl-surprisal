"""Unit tests for shared budget guards and Pedagogical RL / Goldilocks math."""

import numpy as np
import pytest

from shared.budget import BudgetExceededError, BudgetTracker
from shared.surprisal import (
    compute_jump_gaps,
    g_jump,
    g_leak,
    g_mean_gap,
    midtraining_token_weights,
    surprisal_gate_weights,
)


def test_budget_tracker_enforces_cap(tmp_path):
    bt = BudgetTracker(
        model_id="Qwen/Qwen3.5-4B",
        max_usd=1.00,
        log_path=tmp_path / "spend.jsonl",
    )
    # Qwen3.5-4B train is $0.737 / 1M tokens -> 1M tokens ok, 2M exceeds $1.00
    spent = bt.check_and_record("train", 1_000_000, note="step1")
    assert abs(spent - 0.737) < 1e-6
    with pytest.raises(BudgetExceededError):
        bt.check_and_record("train", 500_000, note="step2")
    assert bt.tokens["train"] == 1_000_000


def test_free_tier_zero_cost():
    bt = BudgetTracker(
        model_id="thinkingmachines/Inkling-2-Mini:peft:65536:free",
        max_usd=0.0,
    )
    assert bt.check_and_record("train", 10_000_000) == 0.0
    assert bt.check_and_record("sample", 10_000_000) == 0.0


def test_g_jump_spike_awareness_vs_padding():
    # Paper Fig 10 / Maze intuition: 1 spike of 8 nats hidden among 50 zero-gap tokens
    gaps = np.array([0.0] * 50 + [8.0])
    score_mean = g_mean_gap(gaps, lam=1.0)
    score_spike_b1 = g_jump(gaps, beta=1.0, lam=1.0)
    score_spike_b5 = g_jump(gaps, beta=5.0, lam=1.0)
    assert score_mean > 0.80  # mean hides the spike
    assert score_spike_b1 < 0.02  # beta=1 catches it strongly
    assert score_spike_b5 < score_spike_b1  # larger beta catches even harder


def test_compute_jump_gaps():
    prompt_lps = [None, -2.5, -0.4, -5.0]
    topk_lps = [None, [(1, -0.5)], [(2, -0.4)], [(3, -1.0)]]
    gaps = compute_jump_gaps(prompt_lps, topk_lps, start_idx=1)
    assert np.allclose(gaps, [2.0, 0.0, 4.0])


def test_g_leak_detects_local_window():
    # 10 tokens with no leak, then 5 tokens with +4 nat privileged boost
    lp_nc = [-2.0] * 15
    lp_c = [-2.0] * 10 + [2.0] * 5
    score, max_win = g_leak(lp_c, lp_nc, window_k=5, gamma=0.3)
    assert abs(max_win - 4.0) < 1e-6
    assert abs(score - np.exp(-0.3 * 4.0)) < 1e-6


def test_surprisal_gate_downweights_spikes():
    # logprobs: easy (-0.2), medium (-3.0), spike (-9.0)
    w = surprisal_gate_weights([-0.2, -3.0, -9.0], kappa=1.0, b=-3.0, normalize=False)
    assert w[0] > 0.9
    assert abs(w[1] - 0.5) < 1e-6
    assert w[2] < 0.01


def test_midtraining_weights_mean_normalized():
    s = np.linspace(0.1, 8.0, 100)
    ref = np.linspace(0.2, 4.0, 100)
    for mode in [
        "uniform",
        "hard_top",
        "excess_rho1",
        "pedagogical_low",
        "goldilocks_band",
        "goldilocks_quantile",
    ]:
        w = midtraining_token_weights(s, mode, ref_surprisals=ref)
        assert abs(np.mean(w) - 1.0) < 1e-6
        assert np.all(w >= 0.0)
    # Goldilocks band should peak in the middle, suppress both ends
    wb = midtraining_token_weights(s, "goldilocks_band", low_nats=1.0, high_nats=4.0, normalize_mean_one=False)
    assert wb[30] > wb[0] and wb[30] > wb[-1]
