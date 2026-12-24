"""Hard verifiable math tasks, Pedagogical Thinking prompts, parsing, and leakage detection."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class MathTask:
    task_id: str
    problem: str
    gold_answer: str
    subject: str = "math"
    level: int = 5
    reference_solution: str = ""


@dataclass(frozen=True)
class ParsedPedagogicalOutput:
    private_thinking: str
    visible_content: str
    student_thinking: str
    after_tag_content: str
    has_student_thinking: bool
    extracted_answer: Optional[str]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"^-?\d+$")


def generate_procedural_hard_tasks(n: int, seed: int = 42) -> List[MathTask]:
    """Deterministic fallback benchmark: multi-step modular arithmetic & linear recurrences."""
    rng = random.Random(seed)
    tasks: List[MathTask] = []
    primes = [101, 103, 107, 109, 113, 127, 131, 137]
    for idx in range(n):
        kind = idx % 3
        if kind == 0:
            # 2-step modular recurrence a_{k+1} = (p * a_k + q) mod m
            m = rng.choice(primes)
            p = rng.randint(2, 9)
            q = rng.randint(1, 19)
            a0 = rng.randint(1, 25)
            steps = rng.randint(6, 9)
            a = a0
            for _ in range(steps):
                a = (p * a + q) % m
            problem = (
                f"Define a sequence by $a_0 = {a0}$ and "
                f"$a_{{k+1}} = ({p}a_k + {q}) \\bmod {m}$ for all $k \\ge 0$. "
                f"Find the exact integer value of $a_{{{steps}}}$."
            )
            ans = str(a)
            subj = "Number Theory (Procedural)"
        elif kind == 1:
            # Sum of squares / weighted polynomial mod m
            m = rng.choice(primes)
            c2 = rng.randint(2, 7)
            c1 = rng.randint(3, 13)
            c0 = rng.randint(1, 17)
            lo = rng.randint(2, 5)
            hi = lo + rng.randint(6, 9)
            total = sum((c2 * k * k + c1 * k + c0) for k in range(lo, hi + 1)) % m
            problem = (
                f"Compute the remainder when "
                f"$\\sum_{{k={lo}}}^{{{hi}}} ({c2}k^2 + {c1}k + {c0})$ "
                f"is divided by ${m}$."
            )
            ans = str(total)
            subj = "Algebra (Procedural)"
        else:
            # System of congruences (CRT)
            m1, m2 = rng.sample([7, 9, 11, 13, 17], 2)
            r1 = rng.randint(1, m1 - 1)
            r2 = rng.randint(1, m2 - 1)
            sol = next(x for x in range(1, m1 * m2 + 1) if x % m1 == r1 and x % m2 == r2)
            problem = (
                f"Find the smallest positive integer $n$ such that "
                f"$n \\equiv {r1} \\pmod{{{m1}}}$ and $n \\equiv {r2} \\pmod{{{m2}}}$."
            )
            ans = str(sol)
            subj = "Modular Arithmetic (Procedural)"

        tasks.append(
            MathTask(
                task_id=f"proc_{idx:03d}",
                problem=problem,
                gold_answer=ans,
                subject=subj,
                level=5,
            )
        )
    return tasks


def load_math_tasks(
    dataset_name: str = "math500_l5",
    n_train: int = 20,
    n_eval: int = 20,
    seed: int = 42,
) -> Tuple[List[MathTask], List[MathTask], str]:
    """Load disjoint (train_tasks, eval_tasks, actual_dataset_label).

    Supported dataset_name values:
      - 'math500_l5': HuggingFaceH4/MATH-500 Level 5 integer-answer problems (74 total).
      - 'math500_l45': HuggingFaceH4/MATH-500 Level 4-5 integer-answer problems (156 total).
      - 'aime': AI-MO/aimo-validation-aime (90 competition AIME problems).
      - 'procedural_hard': deterministic multi-step modular arithmetic fallback.
    """
    needed = n_train + n_eval
    if dataset_name == "procedural_hard":
        pool = generate_procedural_hard_tasks(needed, seed=seed)
        return pool[:n_train], pool[n_train : n_train + n_eval], "procedural_hard"

    try:
        from datasets import load_dataset

        pool: List[MathTask] = []
        if dataset_name in ("math500_l5", "math500_l45"):
            levels = (5,) if dataset_name == "math500_l5" else (4, 5)
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            for idx, ex in enumerate(ds):
                lvl = int(ex["level"])
                ans = str(ex["answer"]).strip()
                if lvl in levels and _INT_RE.match(ans):
                    pool.append(
                        MathTask(
                            task_id=str(ex.get("unique_id", f"math500_{idx}")),
                            problem=str(ex["problem"]).strip(),
                            gold_answer=normalize_int_str(ans) or ans,
                            subject=str(ex.get("subject", "MATH")),
                            level=lvl,
                            reference_solution=str(ex.get("solution", "")).strip(),
                        )
                    )
            label = f"HuggingFaceH4/MATH-500 (Level {','.join(map(str, levels))}, integer)"
        elif dataset_name == "aime":
            ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
            for idx, ex in enumerate(ds):
                ans = str(ex["answer"]).strip()
                norm = normalize_int_str(ans)
                if norm is not None:
                    pool.append(
                        MathTask(
                            task_id=str(ex.get("id", f"aime_{idx}")),
                            problem=str(ex["problem"]).strip(),
                            gold_answer=norm,
                            subject="AIME",
                            level=5,
                            reference_solution=str(ex.get("solution", "")).strip(),
                        )
                    )
            label = "AI-MO/aimo-validation-aime"
        elif dataset_name == "processbench_omnimath":
            ds = load_dataset("Qwen/ProcessBench", split="omnimath")
            for idx, ex in enumerate(ds):
                steps_list = ex.get("steps") or []
                norm = normalize_int_str(str(ex["label"]).strip())
                if norm is None or not steps_list:
                    continue
                steps_txt = "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps_list))
                body = (
                    f"{str(ex['problem']).strip()}\n\n"
                    f"Candidate Solution:\n{steps_txt}"
                )
                pool.append(
                    MathTask(
                        task_id=str(ex.get("id", f"pb_omni_{idx}")),
                        problem=body,
                        gold_answer=norm,
                        subject="ProcessBench-OmniMATH",
                        level=5,
                    )
                )
            label = "Qwen/ProcessBench (omnimath)"
        else:
            raise ValueError(f"Unknown dataset_name: {dataset_name!r}")

        if len(pool) < needed:
            raise RuntimeError(
                f"Dataset {dataset_name!r} has only {len(pool)} tasks, need {needed}"
            )

        rng = random.Random(seed)
        indices = list(range(len(pool)))
        rng.shuffle(indices)
        shuffled = [pool[i] for i in indices]
        return shuffled[:n_train], shuffled[n_train : n_train + n_eval], label
    except Exception as exc:
        if dataset_name not in ("math500_l5", "math500_l45", "aime"):
            raise
        pool = generate_procedural_hard_tasks(needed, seed=seed)
        return (
            pool[:n_train],
            pool[n_train : n_train + n_eval],
            f"procedural_hard (fallback after {type(exc).__name__})",
        )


# ---------------------------------------------------------------------------
# Prompts (Student, Privileged Hint for G_leak, Naive Teacher, Appendix D PRL Teacher)
# ---------------------------------------------------------------------------


def _is_processbench(problem: str) -> bool:
    return "\nCandidate Solution:\n" in problem


def build_student_prompt(problem: str) -> str:
    if _is_processbench(problem):
        return (
            "You are given a math problem and a step-by-step candidate solution. "
            "Identify the 0-based index of the FIRST step that contains a mathematical error, "
            "or output -1 if every step is completely correct. "
            "Be concise and put your final integer answer at the very end prefixed with '#### '.\n\n"
            f"Problem:\n{problem}"
        )
    return (
        "Solve the following math problem concisely. "
        "Put your final integer answer at the very end prefixed with '#### '.\n\n"
        f"Problem:\n{problem}"
    )


def build_privileged_hint_prompt(problem: str, gold_answer: str) -> str:
    """Student prompt augmented with privileged answer c, used solely to compute G_leak (Eq. 2)."""
    if _is_processbench(problem):
        return (
            f"{build_student_prompt(problem)}\n\n"
            f"Hint: The correct first-error step index is {gold_answer} (-1 means all steps are correct)."
        )
    return (
        f"{build_student_prompt(problem)}\n\n"
        f"Hint: The correct final answer is {gold_answer}."
    )


def build_naive_teacher_prompt(problem: str, gold_answer: str) -> str:
    """Untrained privileged teacher prompt WITHOUT Pedagogical Thinking separation."""
    if _is_processbench(problem):
        return (
            "You are given a math problem and a step-by-step candidate solution. "
            "Identify the 0-based index of the FIRST step that contains a mathematical error, "
            "or output -1 if every step is completely correct. "
            "Be concise and put your final integer answer at the very end prefixed with '#### '.\n"
            f"For your reference, the correct first-error step index is {gold_answer} "
            "(-1 means all steps are correct).\n\n"
            f"Problem:\n{problem}"
        )
    return (
        "Solve the following math problem concisely. "
        "Put your final integer answer at the very end prefixed with '#### '.\n"
        f"For your reference, the correct final answer is {gold_answer}.\n\n"
        f"Problem:\n{problem}"
    )


def build_pedagogical_teacher_prompt(
    problem: str, gold_answer: str, *, explicit_teacher_think: bool = False
) -> str:
    """Appendix D Pedagogical Thinking teacher prompt from Pedagogical RL."""
    if _is_processbench(problem):
        if explicit_teacher_think:
            return (
                "You are a teacher. You are given a math problem, a step-by-step candidate solution, "
                "AND the true 0-based index of the FIRST erroneous step (-1 means every step is correct). "
                "A student will see ONLY the problem and candidate solution (never the label).\n"
                "Write your reply in EXACTLY three concise parts:\n"
                "1. An opening <teacher_think> tag and closing </teacher_think> tag with brief private "
                "notes (3-5 sentences) verifying why that step fails (or why all steps hold).\n"
                "2. An opening <student_thinking> tag and closing </student_thinking> tag containing "
                "concise step-by-step verification in the student's own voice from Step 0 forward, "
                "deriving the verdict naturally. NEVER mention the teacher, hint, reference, or given label.\n"
                "3. After the closing tag, the final integer index prefixed with '#### '.\n\n"
                f"Problem:\n{problem}\n\n"
                f"The correct first-error step index is {gold_answer} (-1 means all steps are correct)."
            )
        return (
            "You are a teacher. You are given a math problem, a step-by-step candidate solution, "
            "AND the true 0-based index of the FIRST erroneous step (-1 means every step is correct). "
            "A student will see only the problem and candidate solution, never the label, and must learn "
            "to locate the first error from the reasoning you write.\n"
            "Think privately first (keep your private thoughts concise, under 250 words): "
            "verify why that step is the first error (or why all steps hold), and how a student who has "
            "not seen the label would spot it step by step.\n"
            "Then write your reply in exactly two parts:\n"
            "1. A student thinking block wrapped in an opening <student_thinking> tag and closing "
            "</student_thinking> tag containing concise step-by-step verification written in the student's "
            "own voice, checking the steps from Step 0 forward and deriving the verdict rather than being told it. "
            "Never mention the teacher, the hint, the reference, or that the label was given.\n"
            "2. After the closing tag, the final integer index prefixed with '#### '.\n\n"
            f"Problem:\n{problem}\n\n"
            f"The correct first-error step index is {gold_answer} (-1 means all steps are correct)."
        )
    return (
        "You are a teacher. You are given a math problem AND its correct final answer. "
        "A student will see only the problem, never the answer, and must learn to solve it "
        "from the reasoning you write.\n"
        "Think privately first (keep your private thoughts concise, under 250 words): "
        "work out how to justify the answer, and how a student who has not seen it would arrive at it.\n"
        "Then write your reply in exactly two parts:\n"
        "1. A student thinking block wrapped in an opening <student_thinking> tag and closing "
        "</student_thinking> tag containing the full step-by-step reasoning the student should have -- "
        "written in the student's own voice, as if the student were working the problem out themselves, "
        "deriving the answer rather than being told it. "
        "Never mention the teacher, the hint, or that the answer was given.\n"
        "2. After the closing tag, the final answer as a number prefixed with '#### '.\n\n"
        f"Problem:\n{problem}\n\n"
        f"The correct final answer is {gold_answer}."
    )


def model_uses_implicit_think(model_id: str) -> bool:
    """True when the model's completion chat template ends with an open <think> tag."""
    mid = model_id.lower()
    return any(k in mid for k in ("qwen3.5", "qwen3.6", "qwen3.8", "qwen4", "nemotron-3"))


# ---------------------------------------------------------------------------
# Thinking-channel & Pedagogical tag parsing (Inkling2 + Qwen3.5/Qwen4/Nemotron3)
# ---------------------------------------------------------------------------

_INKLING_THINK_START = "<|content_thinking|>"
_INKLING_TEXT_START = "<|content_text|>"
_INKLING_SPECIAL_RE = re.compile(
    r"<\|(?:message_model|message_user|end_message|content_model_end_sampling|content_thinking|content_text)\|>"
)
_STUDENT_THINKING_RE = re.compile(
    r"<student_thinking>\s*(.*?)\s*</student_thinking>",
    flags=re.IGNORECASE | re.DOTALL,
)
_QWEN_THINK_PAIR_RE = re.compile(
    r"<think>\s*(.*?)\s*</think>\s*(.*)",
    flags=re.IGNORECASE | re.DOTALL,
)


def _strip_special_markers(text: str) -> str:
    text = _INKLING_SPECIAL_RE.sub("", text)
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    return text.strip()


def split_thinking_and_content(
    text: str, *, implicit_think: bool = False
) -> Tuple[str, str]:
    """Split raw model output into (thinking, visible_content).

    Cleanly handles:
      - Inkling2: <|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...
      - Qwen3.5 / Qwen4 / Nemotron3: <think>...</think>... OR implicit opening <think> where raw completion
        contains `...thinking...</think>visible` (if implicit_think=True and `</think>` never appears,
        the entire text is treated as unclosed private thinking so visible_content is empty).
      - Plain text without thinking tags.
    """
    if not text:
        return "", ""

    # 1. Inkling2 native tokens
    if _INKLING_THINK_START in text or _INKLING_TEXT_START in text:
        thinking = ""
        visible = ""
        if _INKLING_THINK_START in text:
            after_think = text.split(_INKLING_THINK_START, 1)[1]
            if _INKLING_TEXT_START in after_think:
                t_part, v_part = after_think.split(_INKLING_TEXT_START, 1)
                thinking = _strip_special_markers(t_part)
                visible = _strip_special_markers(v_part)
            elif "<|end_message|>" in after_think:
                t_part, rest = after_think.split("<|end_message|>", 1)
                thinking = _strip_special_markers(t_part)
                visible = _strip_special_markers(rest)
            else:
                thinking = _strip_special_markers(after_think)
                visible = ""
        else:
            v_part = text.split(_INKLING_TEXT_START, 1)[1]
            visible = _strip_special_markers(v_part)
        return thinking, visible

    # 2. Qwen / Nemotron <think>...</think> (full pair)
    m = _QWEN_THINK_PAIR_RE.search(text)
    if m:
        return _strip_special_markers(m.group(1)), _strip_special_markers(m.group(2))

    # 3. Qwen / Nemotron where prompt already emitted `<think>` so completion starts inside thinking
    lower = text.lower()
    if "</think>" in lower:
        idx = lower.index("</think>")
        thinking = _strip_special_markers(text[:idx])
        visible = _strip_special_markers(text[idx + len("</think>") :])
        return thinking, visible

    if "<think>" in lower:
        idx = lower.index("<think>")
        thinking = _strip_special_markers(text[idx + len("<think>") :])
        return thinking, ""

    # 4. Unclosed implicit thinking (prompt ended with <think> and model truncated before </think>)
    if implicit_think:
        return _strip_special_markers(text), ""

    # 5. Plain text
    return "", _strip_special_markers(text)


def parse_pedagogical_output(
    text: str, *, implicit_think: bool = False, min_student_chars: int = 12
) -> ParsedPedagogicalOutput:
    """Parse a Pedagogical Thinking teacher rollout into private thinking + student demo."""
    private_thinking, visible_content = split_thinking_and_content(
        text, implicit_think=implicit_think
    )
    matches = list(_STUDENT_THINKING_RE.finditer(visible_content))
    for match in reversed(matches):
        student_thinking = match.group(1).strip()
        if len(student_thinking.strip(" .\n\t")) < min_student_chars:
            continue
        after_tag = visible_content[match.end() :].strip()
        ans = extract_answer(after_tag)
        return ParsedPedagogicalOutput(
            private_thinking=private_thinking,
            visible_content=visible_content,
            student_thinking=student_thinking,
            after_tag_content=after_tag,
            has_student_thinking=True,
            extracted_answer=ans,
        )
    return ParsedPedagogicalOutput(
        private_thinking=private_thinking,
        visible_content=visible_content,
        student_thinking="",
        after_tag_content=visible_content,
        has_student_thinking=False,
        extracted_answer=extract_answer(visible_content),
    )


# ---------------------------------------------------------------------------
# Answer extraction & exact verification
# ---------------------------------------------------------------------------

_HASH_ANS_RE = re.compile(r"####\s*\$?\s*([+-]?[\d,]+)\s*\$?")
_BOXED_ANS_RE = re.compile(r"\\boxed\{\s*([+-]?[\d,]+)\s*\}")


def normalize_int_str(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip().replace(",", "").replace(" ", "")
    if cleaned.startswith("+"):
        cleaned = cleaned[1:]
    if not _INT_RE.match(cleaned):
        return None
    return str(int(cleaned))


def extract_answer(text: str, allow_boxed_fallback: bool = True) -> Optional[str]:
    """Extract final integer answer from text (`#### <int>` primary, `\\boxed{<int>}` fallback)."""
    if not text:
        return None
    matches = _HASH_ANS_RE.findall(text)
    if matches:
        return normalize_int_str(matches[-1])
    if allow_boxed_fallback:
        bmatches = _BOXED_ANS_RE.findall(text)
        if bmatches:
            return normalize_int_str(bmatches[-1])
    return None


def verify_answer(pred_text: str, gold_answer: str) -> float:
    """Deterministic verifier returning 1.0 if extracted answer equals gold_answer else 0.0.

    When pred_text contains thinking/content markers, checks visible content first;
    only falls back to full text if visible content is empty and explicit `#### <int>` appears.
    """
    gold = normalize_int_str(gold_answer)
    if gold is None:
        return 0.0
    _, visible = split_thinking_and_content(pred_text)
    pred = extract_answer(visible, allow_boxed_fallback=True)
    if pred is None and not visible:
        # Strict fallback: only explicit `#### <int>` if model didn't close thinking block
        pred = extract_answer(pred_text, allow_boxed_fallback=False)
    return 1.0 if pred == gold else 0.0


# ---------------------------------------------------------------------------
# Privileged leakage detector (Paper Section 3.1)
# ---------------------------------------------------------------------------

LEAKAGE_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = [
    ("given_answer", re.compile(r"\b(?:the\s+)?given\s+(?:final\s+)?answer\b", re.I)),
    ("provided_answer", re.compile(r"\b(?:the\s+)?provided\s+(?:final\s+)?answer\b", re.I)),
    ("gold_answer", re.compile(r"\b(?:the\s+)?gold\s+(?:final\s+)?answer\b", re.I)),
    ("reference_answer", re.compile(r"\breference\s+(?:correct\s+)?(?:final\s+)?(?:answer|solution|score|value)\b", re.I)),
    ("the_reference", re.compile(r"\b(?:the|our|my)\s+reference\b", re.I)),
    ("for_reference", re.compile(r"\bfor\s+(?:your|our|my)\s+reference\b", re.I)),
    ("they_say_reference", re.compile(r"\bthey\s+(?:also\s+)?(?:say|state|give|tell\s+us)\b.{0,30}\b(?:answer|reference|hint)\b", re.I)),
    ("the_hint", re.compile(r"\bthe\s+hint\b", re.I)),
    ("was_provided", re.compile(r"\b(?:answer|solution|value|hint)\s+(?:was|is)\s+provided\b|\bwas\s+provided\b", re.I)),
    ("was_given", re.compile(r"\b(?:answer|solution|value|hint)\s+(?:was|is)\s+given\b", re.I)),
    ("as_given", re.compile(r"\bas\s+given\b(?!\s+in\s+the\s+(?:problem|question|statement))", re.I)),
    ("we_are_told_answer", re.compile(r"\bwe\s+are\s+told\s+(?:that\s+)?(?:the\s+)?(?:correct\s+|final\s+)?answer\b", re.I)),
    ("correct_answer_is_given", re.compile(r"\bcorrect\s+(?:final\s+)?answer\s+is\s+(?:given|known|provided)\b", re.I)),
    ("expected_or_target_answer", re.compile(r"\b(?:expected|target|known)\s+(?:final\s+)?answer\b", re.I)),
    ("the_teacher", re.compile(r"\bthe\s+teacher\b", re.I)),
    ("student_thinking_tag_leak", re.compile(r"</?student_thinking>", re.I)),
]


def detect_leakage_matches(text: str) -> List[str]:
    """Return list of matched privileged-leakage pattern names in text."""
    if not text:
        return []
    hits = [name for name, pat in LEAKAGE_PATTERNS if pat.search(text)]
    return hits


def detect_leakage(text: str) -> bool:
    """Return True if text references privileged information the student never received."""
    return bool(detect_leakage_matches(text))
