"""Fast unit tests for Experiment #4 (Pedagogical RL)."""

from __future__ import annotations

import numpy as np
import pytest
import tml_renderers

from exp_prl.prl import build_gated_sft_weights, compute_group_advantages
from exp_prl.tasks import (
    build_pedagogical_teacher_prompt,
    build_privileged_hint_prompt,
    build_student_prompt,
    detect_leakage,
    extract_answer,
    parse_pedagogical_output,
    split_thinking_and_content,
    verify_answer,
)
from shared.surprisal import g_jump, g_mean_gap
from shared.tinker_utils import render_sft_example


def test_parse_inkling2_thinking_and_pedagogical_tags() -> None:
    raw = (
        "<|message_model|><|content_thinking|>"
        "Private note: the given answer is 144, so let's show circular permutation."
        "<|end_message|><|message_model|><|content_text|>"
        "<student_thinking>\nFix one person at the round table, then arrange the rest.\n"
        "Total = 4! * 6 = 144.\n</student_thinking>\n#### 144"
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed = parse_pedagogical_output(raw)
    assert parsed.has_student_thinking is True
    assert "given answer is 144" in parsed.private_thinking
    assert "given answer" not in parsed.student_thinking
    assert "Fix one person" in parsed.student_thinking
    assert parsed.extracted_answer == "144"
    assert detect_leakage(parsed.private_thinking) is True
    assert detect_leakage(parsed.student_thinking) is False


def test_parse_qwen_thinking_with_and_without_opening_tag() -> None:
    # Full <think>...</think>
    raw_full = (
        "<think>Privately check the hint: answer is 284.</think>\n"
        "<student_thinking>Compute sum of proper divisors of 220.</student_thinking>\n#### 284"
    )
    p1 = parse_pedagogical_output(raw_full)
    assert p1.has_student_thinking is True
    assert "Privately check" in p1.private_thinking
    assert "sum of proper divisors" in p1.student_thinking
    assert p1.extracted_answer == "284"

    # Implicit opening <think> (Qwen3.5/Qwen4/Nemotron3 raw completion)
    raw_implicit = (
        "Private scratchpad: answer is -7.</think>\n"
        "<student_thinking>Solve 2x + 14 = 0 to get x = -7.</student_thinking>\n#### -7"
    )
    p2 = parse_pedagogical_output(raw_implicit)
    assert p2.has_student_thinking is True
    assert "Private scratchpad" in p2.private_thinking
    assert "2x + 14 = 0" in p2.student_thinking
    assert p2.extracted_answer == "-7"


def test_parse_missing_student_thinking_tag() -> None:
    raw = "<|message_model|><|content_thinking|>Thinking<|end_message|><|message_model|><|content_text|>#### 42"
    parsed = parse_pedagogical_output(raw)
    assert parsed.has_student_thinking is False
    assert parsed.student_thinking == ""
    assert parsed.extracted_answer == "42"


def test_answer_extraction_and_verification() -> None:
    assert extract_answer("Therefore the result is #### 1,234") == "1234"
    assert extract_answer("Final: #### 007") == "7"
    assert extract_answer("Final: #### -42") == "-42"
    assert extract_answer("So we get \\boxed{512}.") == "512"
    assert verify_answer("<|content_thinking|>guess 99<|content_text|>#### 42", "42") == 1.0
    assert verify_answer("<|content_thinking|>guess 42<|content_text|>#### 99", "42") == 0.0
    assert verify_answer("<|content_thinking|>unfinished 42", "42") == 0.0
    assert verify_answer("Final answer is #### 042", "42") == 1.0


def test_leakage_detector_precision_and_recall() -> None:
    # True positives
    for leaky in [
        "Since the given answer is 42, we work backwards.",
        "According to the provided answer, x must equal 5.",
        "Using the hint, we know the result is 10.",
        "We are told the answer is 17.",
        "From the reference solution, factor the polynomial.",
        "The answer was provided so let's justify it.",
        "As the teacher said, compute mod 7.",
        "They also say reference correct final answer 27648.",
    ]:
        assert detect_leakage(leaky) is True, f"Missed leakage: {leaky}"

    # True negatives (normal mathematical language)
    for clean in [
        "We are given that x + y = 10 and xy = 21.",
        "Using the equation as given in the problem, substitute x = 3.",
        "Therefore, the final answer is 42.",
        "Let us check our answer by plugging back into the quadratic.",
    ]:
        assert detect_leakage(clean) is False, f"False positive: {clean}"


def test_spike_aware_vs_mean_gap_padding_resistance() -> None:
    # Trajectory A: single huge 12-nat jump hidden inside 200 predictable 0.1-nat padding tokens
    padded_spike = np.concatenate([np.full(200, 0.1), np.array([12.0])])
    # Trajectory B: smooth 40-step derivation with moderate 0.8-nat steps and NO unreachable jump
    smooth_steps = np.full(40, 0.8)

    # Mean-gap reward gets fooled by padding!
    assert g_mean_gap(padded_spike, lam=1.0) > g_mean_gap(smooth_steps, lam=1.0)
    # Spike-aware G_jump (beta=1.0) penalizes the 12-nat jump far more than smooth steps!
    assert g_jump(padded_spike, beta=1.0, lam=1.0) < g_jump(smooth_steps, beta=1.0, lam=1.0)

    # Conjunctive reward: R_acc = 0 zeroes out even a perfectly reachable trajectory
    r_acc_wrong = 0.0
    assert r_acc_wrong * g_jump(smooth_steps, beta=1.0, lam=1.0) == 0.0


def test_grpo_group_advantage_centering() -> None:
    advs = compute_group_advantages([0.0, 0.0, 0.4, 0.8])
    assert pytest.approx(sum(advs), abs=1e-9) == 0.0
    assert advs[3] > advs[2] > 0.0 > advs[0]
    # Zero-variance group yields all zeros
    assert compute_group_advantages([0.5, 0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_group_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]


def test_surprisal_gated_weights_downweight_spikes() -> None:
    # 4 prompt tokens (w=0) + 4 assistant tokens (w=1): token index 6 is a -10.0 logp spike
    sft_w = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    asst_lps = [-0.2, -0.5, -10.0, -0.3]
    gw = build_gated_sft_weights(sft_w, assistant_start=4, assistant_logprobs=asst_lps, kappa=1.0, b=-3.0)
    assert gw[:4] == [0.0, 0.0, 0.0, 0.0]
    assert gw[6] < 0.01  # Spike strongly suppressed
    assert gw[4] > 1.0 and gw[5] > 1.0 and gw[7] > 1.0
    assert pytest.approx(float(np.mean(gw[4:])), abs=1e-6) == 1.0


@pytest.mark.parametrize(
    "renderer_cls",
    [
        tml_renderers.renderers.Inkling2,
        tml_renderers.renderers.Qwen35,
        tml_renderers.renderers.Qwen4,
        tml_renderers.renderers.Nemotron3,
    ],
)
def test_sft_assistant_token_alignment_for_g_leak(renderer_cls) -> None:
    """Assistant token slices with and without privileged hint c must match identically."""
    renderer = renderer_cls()
    problem = "Find x if 2x + 3 = 11."
    st_think = "Subtract 3 from both sides to get 2x = 8, then divide by 2 to get x = 4."
    ans = "#### 4"

    toks_nc, w_nc = render_sft_example(
        renderer,
        [
            {"role": "user", "content": build_student_prompt(problem)},
            {"role": "assistant", "reasoning_content": st_think, "content": ans},
        ],
    )
    toks_wc, w_wc = render_sft_example(
        renderer,
        [
            {"role": "user", "content": build_privileged_hint_prompt(problem, "4")},
            {"role": "assistant", "reasoning_content": st_think, "content": ans},
        ],
    )
    s_nc = next(i for i, w in enumerate(w_nc) if w > 0.0)
    s_wc = next(i for i, w in enumerate(w_wc) if w > 0.0)
    assert toks_nc[s_nc:] == toks_wc[s_wc:]
    assert s_wc > s_nc  # Hint adds prompt tokens only


def test_teacher_prompt_contains_appendix_d_instructions() -> None:
    p = build_pedagogical_teacher_prompt("What is 2+2?", "4")
    assert "<student_thinking>" in p
    assert "</student_thinking>" in p
    assert "<student_thinking>...</student_thinking>" not in p
    assert "#### " in p
    assert "The correct final answer is 4." in p


def test_parse_pedagogical_rejects_unclosed_implicit_think_and_placeholder() -> None:
    # Truncated inside implicit <think> while quoting placeholder tags from instructions
    truncated = (
        "Here's a thinking process:\n"
        "I must produce <student_thinking>...</student_thinking> and #### 42.\n"
        "Let me work through the polynomial roots..."
    )
    parsed = parse_pedagogical_output(truncated, implicit_think=True)
    assert not parsed.has_student_thinking
    assert parsed.visible_content == ""
    assert parsed.extracted_answer is None

    # Closed </think> with placeholder first, real block second -> picks the real block
    closed = (
        "Private derivation using hint 42.</think>\n"
        "Note: <student_thinking>...</student_thinking>\n"
        "<student_thinking>First factor the expression into two terms and evaluate modulo 7 to get 42.</student_thinking>\n"
        "#### 42"
    )
    parsed2 = parse_pedagogical_output(closed, implicit_think=True)
    assert parsed2.has_student_thinking
    assert "factor the expression" in parsed2.student_thinking
    assert parsed2.extracted_answer == "42"


def test_compute_batch_advantages_handles_bimodal_groups() -> None:
    from exp_prl.prl import compute_batch_advantages

    # Prompt 1: 4/4 correct, Prompt 2: 0/4 correct -> per-prompt GRPO gives all 0s!
    g1 = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    g2 = compute_group_advantages([0.0, 0.0, 0.0, 0.0])
    assert all(a == 0.0 for a in g1 + g2)

    # Batch-level centering (REINFORCE++) gives nonzero +1 / -1 signal
    batch = compute_batch_advantages([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert all(a > 0.9 for a in batch[:4])
    assert all(a < -0.9 for a in batch[4:])


def test_student_no_think_prefix_alignment_and_processbench_prompts() -> None:
    from exp_prl.prl import render_student_prompt_tokens, render_student_sft_tokens
    from shared.tinker_utils import get_renderer

    pb_problem = "Prove x=1.\n\nCandidate Solution:\nStep 0: Assume x=2.\nStep 1: Therefore x=1."
    assert "FIRST step" in build_student_prompt(pb_problem)
    assert "first-error step index is -1" in build_pedagogical_teacher_prompt(pb_problem, "-1")
    assert verify_answer("All steps check out.\n#### -1", "-1") == 1.0
    assert verify_answer("Step 0 fails.\n#### 0", "-1") == 0.0

    for mid in ["nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "Qwen/Qwen3.5-4B"]:
        r = get_renderer(mid)
        p_toks = render_student_prompt_tokens(r, build_student_prompt(pb_problem), student_no_think=True)
        s_toks, s_w = render_student_sft_tokens(
            r, build_student_prompt(pb_problem), "Step 0 is wrong.", "#### 0", student_no_think=True
        )
        assert s_toks[: len(p_toks)] == p_toks
        assert all(w == 0.0 for w in s_w[: len(p_toks)])
        assert all(w == 1.0 for w in s_w[len(p_toks) :])
        assert len(s_toks) > len(p_toks)
