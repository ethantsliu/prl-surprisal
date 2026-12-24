"""Fast unit tests for Experiment #3 (Goldilocks Surprisal-Gated CPT)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import pytest

from exp_goldilocks.data import (
    CPTDocument,
    DatasetBundle,
    answers_match,
    extract_boxed_answer,
    inject_spike_noise,
)
from exp_goldilocks.plot import plot_clean_vs_noisy_pareto, plot_goldilocks_summary
from exp_goldilocks.run_cpt import (
    DEFAULT_ARMS,
    build_corpus_unshifted_weights,
    call_with_retry,
    compute_nll_and_buckets,
    extract_active_surprisals,
    format_summary_table,
    train_and_eval_arm,
)
from shared.budget import BudgetExceededError, BudgetTracker
from shared.tinker_utils import BudgetedTinkerSession


def test_token_surprisal_alignment_no_off_by_one():
    """Explicitly verify 1:1 alignment between prompt_logprobs[k], target seq[k], and weight[k]."""
    # Unique token IDs so we can detect any off-by-one shift immediately
    seq = [100, 101, 102, 103, 104, 105]
    # Unique huge spike at index k=3 (predicting token 103 given [100, 101, 102])
    prompt_logprobs = [None, -0.5, -0.5, -9.0, -0.5, -0.5]

    active_s = extract_active_surprisals(seq, prompt_logprobs)
    assert active_s.shape == (5,)
    # active_s[2] corresponds to index 3 -> token 103
    assert np.allclose(active_s, [0.5, 0.5, 9.0, 0.5, 0.5])

    # Under pedagogical_low (high_nats=3.5), ONLY token 103 should be suppressed (~0)
    unshifted_w, _ = build_corpus_unshifted_weights(
        [seq],
        [active_s],
        mode="pedagogical_low",
        high_nats=3.5,
        kappa=2.0,
        normalize_mean_one=False,
    )
    w = unshifted_w[0]
    assert len(w) == len(seq)
    assert w[0] == 0.0

    # Verify exact Datum constructed by BudgetedTinkerSession.forward_backward_ce
    captured_datums: List[Any] = []

    class _FakeFuture:
        def result(self):
            return type("FBOut", (), {"metrics": {"loss": 1.0}})()

    class _FakeTC:
        def forward_backward(self, datums, loss_fn="cross_entropy"):
            captured_datums.extend(datums)
            return _FakeFuture()

    sess = object.__new__(BudgetedTinkerSession)
    sess.budget = BudgetTracker("thinkingmachines/Inkling-2-Mini:peft:65536:free", max_usd=0.0)
    sess.forward_backward_ce(_FakeTC(), [seq], [w], note="align_test")

    assert len(captured_datums) == 1
    datum = captured_datums[0]
    tgt = list(datum.loss_fn_inputs["target_tokens"].tolist())
    w_shifted = list(datum.loss_fn_inputs["weights"].tolist())
    assert tgt == [101, 102, 103, 104, 105]
    # Spike token 103 is at shifted position 2 -> must have the suppressed weight (< 0.01)
    idx_103 = tgt.index(103)
    assert idx_103 == 2
    assert w_shifted[idx_103] < 0.01
    # Immediate neighbors (102 and 104) must NOT be suppressed (> 0.99)
    assert w_shifted[idx_103 - 1] > 0.99
    assert w_shifted[idx_103 + 1] > 0.99


def test_corpus_weight_normalization_and_matched_active_fraction():
    """All 5 arms must have global mean(w_t) == 1.0; hard_top and goldilocks_quantile match active frac."""
    rng = np.random.default_rng(7)
    docs_tokens = [[10 + i] * 41 for i in range(5)]  # 40 active tokens per doc -> 200 total
    docs_surps = [rng.exponential(scale=1.5, size=40).tolist() for _ in range(5)]

    active_fracs = {}
    for arm in DEFAULT_ARMS:
        unshifted, stats = build_corpus_unshifted_weights(
            docs_tokens,
            docs_surps,
            arm,
            keep_frac=0.5,
            low_nats=0.3,
            high_nats=3.5,
            kappa=2.0,
            normalize_mean_one=True,
        )
        all_active_w = np.concatenate([np.asarray(w[1:]) for w in unshifted])
        assert all_active_w.size == 200
        assert abs(float(np.mean(all_active_w)) - 1.0) < 1e-6
        assert abs(stats["mean_active_weight"] - 1.0) < 1e-6
        assert np.all(all_active_w >= 0.0)
        assert all(w[0] == 0.0 for w in unshifted)
        active_fracs[arm] = stats["active_frac_nonzero"]

    # Both hard_top and goldilocks_quantile select 50% of active tokens
    assert abs(active_fracs["hard_top"] - 0.5) <= 0.02
    assert abs(active_fracs["goldilocks_quantile"] - 0.5) <= 0.02


def test_weight_edge_cases():
    """Short sequences, constant surprisals, and spike noise injection work cleanly."""
    # Length-2 doc (1 active token)
    w, stats = build_corpus_unshifted_weights([[1, 2]], [[1.5]], "goldilocks_band")
    assert len(w[0]) == 2 and w[0][0] == 0.0 and abs(w[0][1] - 1.0) < 1e-6
    assert stats["n_active_tokens"] == 1

    # Constant surprisals shouldn't produce NaN or zero division
    w_const, _ = build_corpus_unshifted_weights(
        [[1, 2, 3, 4, 5]], [[2.0, 2.0, 2.0, 2.0]], "goldilocks_quantile", keep_frac=0.5
    )
    assert np.all(np.isfinite(w_const[0]))
    assert abs(np.mean(w_const[0][1:]) - 1.0) < 1e-6

    # Spike noise injection inserts a visible blob
    import random

    noisy = inject_spike_noise("The derivative of x^2 is 2x everywhere.", random.Random(0))
    assert "[CORRUPT_BLOB:" in noisy


def test_boxed_answer_extraction_and_matching():
    assert extract_boxed_answer("Hence the answer is $\\boxed{\\frac{9}{7}}$.") == "\\frac{9}{7}"
    assert extract_boxed_answer("First \\boxed{1}, wait no, \\boxed{2}.") == "2"
    assert extract_boxed_answer("No box here.") is None
    assert answers_match("\\dfrac{9}{7}", "\\frac{9}{7}")
    assert answers_match("1,250", "1250")
    assert answers_match("\\frac{1}{2}", "0.5")
    assert not answers_match("3", "4")


def test_surprisal_bucket_breakdown_uses_fixed_base_buckets():
    toks = [[1, 2, 3, 4, 5]]
    # Base surprisals: easy (0.1), goldilocks (1.0, 2.0), spike (5.0)
    base_s = [[0.1, 1.0, 2.0, 5.0]]
    # Trained model improves goldilocks by -0.5, hurts easy by +0.2, unchanged on spike
    eval_lps = [[None, -0.3, -0.5, -1.5, -5.0]]
    res = compute_nll_and_buckets(toks, eval_lps, base_surprisals=base_s, low_nats=0.3, high_nats=3.5)
    assert abs(res["buckets"]["easy"]["mean_nll"] - 0.3) < 1e-6
    assert abs(res["buckets"]["goldilocks"]["mean_nll"] - 1.0) < 1e-6
    assert abs(res["buckets"]["spike"]["mean_nll"] - 5.0) < 1e-6
    assert res["buckets"]["easy"]["n_tokens"] == 1
    assert res["buckets"]["goldilocks"]["n_tokens"] == 2
    assert res["buckets"]["spike"]["n_tokens"] == 1


def test_retry_never_retries_budget_exceeded():
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise BudgetExceededError("over budget")

    with pytest.raises(BudgetExceededError):
        call_with_retry(boom, max_retries=3, base_delay=0.01)
    assert calls["n"] == 1


def test_mocked_train_eval_and_plot_pipeline(tmp_path: Path):
    """End-to-end smoke test of mocked training, evaluation, summary table, and 3-panel plot."""

    @dataclass
    class _FakeSampler:
        tag: str

    class _FakeSaveFuture:
        def __init__(self, tag: str):
            self.tag = tag

        def result(self):
            return _FakeSampler(self.tag)

    class _FakeTC:
        def __init__(self):
            self.fb_calls = 0
            self.opt_calls = 0

        def save_weights_and_get_sampling_client(self, name: str = "x"):
            return _FakeSaveFuture(name)

    class _FakeSession:
        def __init__(self):
            self.model_id = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
            self.renderer = None
            self.budget = BudgetTracker(self.model_id, max_usd=0.0)
            self.seen_orders: dict[str, list[list[int]]] = {}

        def create_lora_training_client(self, rank=16, seed=42):
            return _FakeTC()

        def forward_backward_ce(self, tc, sequences, weights_unshifted, note=""):
            tc.fb_calls += 1
            arm = note.split(":")[0]
            self.seen_orders.setdefault(arm, []).append([s[0] for s in sequences])
            return type("FB", (), {"metrics": {"loss": 1.23}})()

        def optim_step(self, tc, learning_rate=1e-4, grad_clip_norm=1.0):
            tc.opt_calls += 1
            return None

        def score_prompt_logprobs_batch(self, sampler, sequences, topk=0, note=""):
            shift = 0.0 if sampler.tag == "base" else -0.12
            out = []
            for seq in sequences:
                # Deterministic base surprisals spanning easy, goldilocks, spike
                vals = [0.1, 1.0, 2.0, 5.0]
                lps = [None] + [-(vals[i % len(vals)] + shift) for i in range(len(seq) - 1)]
                out.append((lps, []))
            return out

    train_docs = [
        CPTDocument(f"tr_{i}", "txt", [100 + i, 2, 3, 4, 5], "target_train", "p", "1")
        for i in range(6)
    ]
    eval_docs = [
        CPTDocument(f"ev_{i}", "txt", [200 + i, 2, 3, 4, 5], "target_eval", "p", "1")
        for i in range(4)
    ]
    anchor_docs = [
        CPTDocument(f"an_{i}", "txt", [300 + i, 2, 3, 4, 5], "anchor_eval")
        for i in range(3)
    ]
    bundle = DatasetBundle(train_docs, eval_docs, anchor_docs, config={})
    train_s = [[0.1, 1.0, 2.0, 5.0] for _ in train_docs]
    base_eval_s = [[0.1, 1.0, 2.0, 5.0] for _ in eval_docs]
    sess = _FakeSession()

    base_t_lps = [[None, -0.1, -1.0, -2.0, -5.0] for _ in eval_docs]
    base_a_lps = [[None, -0.1, -1.0, -2.0, -5.0] for _ in anchor_docs]
    results = {
        "config": {
            "model": sess.model_id,
            "epochs": 1,
            "low_nats": 0.3,
            "high_nats": 3.5,
            "kappa": 2.0,
            "keep_frac": 0.5,
        },
        "token_counts": {"train_active": 24},
        "base_eval": {
            "target_eval": compute_nll_and_buckets(
                [d.tokens for d in eval_docs], base_t_lps, base_surprisals=base_eval_s
            ),
            "anchor_eval": compute_nll_and_buckets([d.tokens for d in anchor_docs], base_a_lps),
            "accuracy_eval": None,
        },
        "arms": {},
    }

    for arm in ["uniform", "hard_top", "goldilocks_band"]:
        results["arms"][arm] = train_and_eval_arm(
            sess,  # type: ignore[arg-type]
            bundle,
            train_s,
            base_eval_s,
            arm,
            epochs=1,
            batch_size=3,
            lr=1e-4,
            rank=8,
            seed=42,
            keep_frac=0.5,
            low_nats=0.3,
            high_nats=3.5,
            kappa=2.0,
            skip_accuracy=True,
        )

    # Identical batch order across all arms!
    assert sess.seen_orders["uniform"] == sess.seen_orders["hard_top"]
    assert sess.seen_orders["uniform"] == sess.seen_orders["goldilocks_band"]

    table = format_summary_table(results)
    assert "goldilocks_band" in table and "hard_top" in table

    cache_path = tmp_path / "surprisal_cache.json"
    cache_path.write_text(json.dumps({"surprisals": train_s}))
    fig_path = tmp_path / "goldilocks_summary.png"
    plot_goldilocks_summary(results, cache_path, fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 10_000

    cmp_path = tmp_path / "clean_vs_noisy_pareto.png"
    plot_clean_vs_noisy_pareto(results, results, cmp_path)
    assert cmp_path.exists() and cmp_path.stat().st_size > 10_000
