"""Dataset loading, answer grading, and optional spike-noise injection for Goldilocks CPT."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import datasets


@dataclass
class CPTDocument:
    """Single mid-training or evaluation document."""

    doc_id: str
    text: str
    tokens: List[int]
    domain: str  # "target_train" | "target_eval" | "anchor_eval"
    problem: Optional[str] = None
    gold_answer: Optional[str] = None
    level: Optional[str] = None
    subject: Optional[str] = None
    has_injected_noise: bool = False


@dataclass
class DatasetBundle:
    """Strictly disjoint train, target-eval, and forgetting-anchor splits."""

    train_docs: List[CPTDocument]
    target_eval_docs: List[CPTDocument]
    anchor_eval_docs: List[CPTDocument]
    config: Dict[str, object]


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the content inside the last \\boxed{...} expression, handling nested braces."""
    if not text:
        return None
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        # Also accept \fbox{...} as fallback
        marker = "\\fbox{"
        idx = text.rfind(marker)
        if idx == -1:
            return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def normalize_math_answer(ans: str) -> str:
    """Normalize LaTeX math answer strings for clean exact-match comparison."""
    s = ans.strip()
    # Strip outer $ or \( \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    # Remove trailing sentence punctuation
    s = s.rstrip(".").strip()
    # Canonicalize fractions and formatting commands
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("$", "")
    # Unwrap simple \text{...} or \mathrm{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", s)
    # Remove thousands commas inside numbers (e.g. 1,234 -> 1234)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Collapse all whitespace
    s = re.sub(r"\s+", "", s)
    return s


def answers_match(pred: Optional[str], gold: Optional[str]) -> bool:
    """Return True if predicted and gold answers match after normalization."""
    if pred is None or gold is None:
        return False
    p = normalize_math_answer(pred)
    g = normalize_math_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    # Try simple numeric equality (e.g., 0.5 vs 1/2, or 2.0 vs 2)
    try:
        pf = _try_parse_number(p)
        gf = _try_parse_number(g)
        if pf is not None and gf is not None and abs(pf - gf) <= 1e-6:
            return True
    except ValueError:
        pass
    return False


def _try_parse_number(s: str) -> Optional[float]:
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        num = float(m.group(2))
        den = float(m.group(3))
        if den != 0:
            return sign * num / den
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return float(s)
    return None


def inject_spike_noise(text: str, rng: random.Random, n_tokens_approx: int = 28) -> str:
    """Inject a short alien/corrupted span (simulating noisy web/OCR scrapes) into text."""
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#@$%&*~^"
    # Each 4-8 char random mixed-symbol chunk encodes to ~5.5-6 BPE tokens (+ wrapper tokens)
    n_chunks = max(2, int(round(max(1, n_tokens_approx - 7) / 5.5)))
    chunks = [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(4, 8)))
        for _ in range(n_chunks)
    ]
    noise_span = " [CORRUPT_BLOB: " + " ".join(chunks) + "] "
    # Insert around the middle of the document so context precedes it
    mid = len(text) // 2
    split_pos = text.find(" ", mid)
    if split_pos == -1:
        return text + noise_span
    return text[:split_pos] + noise_span + text[split_pos:]


def format_math_cpt_doc(problem: str, solution: str, level: str, subject: str) -> str:
    """Format a competition math worked derivation as a clean CPT document."""
    return (
        f"Problem ({subject}, {level}):\n"
        f"{problem.strip()}\n\n"
        f"Solution:\n"
        f"{solution.strip()}"
    )


def _select_math_docs(
    rows: Sequence[Dict[str, str]],
    encode_fn: Callable[[str], List[int]],
    *,
    domain: str,
    n_docs: int,
    levels: Optional[Sequence[str]],
    seed: int,
    min_tokens: int,
    max_tokens: int,
    include_asy: bool,
    spike_noise_frac: float = 0.0,
) -> List[CPTDocument]:
    indices = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    level_set = set(levels) if levels else None
    selected: List[CPTDocument] = []
    for idx in indices:
        if len(selected) >= n_docs:
            break
        row = rows[idx]
        lvl = str(row.get("level", ""))
        if level_set is not None and lvl not in level_set:
            continue
        prob = str(row["problem"])
        sol = str(row["solution"])
        if not include_asy and ("[asy]" in prob or "[asy]" in sol):
            continue
        gold = extract_boxed_answer(sol)
        if gold is None:
            continue
        text = format_math_cpt_doc(prob, sol, lvl, str(row.get("type", "Math")))
        toks = list(encode_fn(text))
        if len(toks) < min_tokens or len(toks) > max_tokens:
            continue
        selected.append(
            CPTDocument(
                doc_id=f"{domain}_{idx}",
                text=text,
                tokens=toks,
                domain=domain,
                problem=prob.strip(),
                gold_answer=gold,
                level=lvl,
                subject=str(row.get("type", "Math")),
                has_injected_noise=False,
            )
        )
    if len(selected) < n_docs:
        raise RuntimeError(
            f"Only found {len(selected)} docs for {domain} (requested {n_docs}); "
            f"relax min/max_tokens or levels."
        )

    # Inject alien-span spikes AFTER doc selection using a dedicated RNG so the exact
    # same underlying math documents are preserved between clean (0.0) and noisy runs.
    # `spike_noise_frac` targets the approximate fraction of training tokens corrupted
    # (e.g., 0.05 -> ~5% of total tokens corrupted via alien spans across ~50% of docs).
    if spike_noise_frac > 0.0:
        noise_rng = random.Random(seed + 99_991)
        doc_prob = min(1.0, max(0.5, spike_noise_frac * 10.0))
        for doc in selected:
            if noise_rng.random() < doc_prob:
                target_noise_toks = max(8, int(round(len(doc.tokens) * (spike_noise_frac / doc_prob))))
                noisy_text = inject_spike_noise(doc.text, noise_rng, n_tokens_approx=target_noise_toks)
                doc.text = noisy_text
                doc.tokens = list(encode_fn(noisy_text))
                doc.has_injected_noise = True
    return selected


def _build_wikitext_anchors(
    wt_rows: Sequence[Dict[str, str]],
    encode_fn: Callable[[str], List[int]],
    *,
    n_anchor: int,
    seed: int,
    min_tokens: int = 128,
    max_tokens: int = 384,
) -> List[CPTDocument]:
    """Pack clean WikiText-2 validation prose paragraphs into forgetting-anchor documents."""
    clean_paras: List[str] = []
    for row in wt_rows:
        t = str(row["text"]).strip()
        if not t or t.startswith("="):
            continue
        if len(t) < 80:
            continue
        clean_paras.append(t)

    # Group consecutive paragraphs into ~min_tokens..max_tokens chunks
    chunks: List[Tuple[int, str, List[int]]] = []
    buf: List[str] = []
    buf_toks: List[int] = []
    chunk_idx = 0
    for para in clean_paras:
        candidate = "\n\n".join(buf + [para])
        toks = list(encode_fn(candidate))
        if len(toks) > max_tokens:
            if len(buf_toks) >= min_tokens:
                chunks.append((chunk_idx, "\n\n".join(buf), buf_toks))
                chunk_idx += 1
            single_toks = list(encode_fn(para))
            if min_tokens <= len(single_toks) <= max_tokens:
                chunks.append((chunk_idx, para, single_toks))
                chunk_idx += 1
                buf, buf_toks = [], []
            elif len(single_toks) < min_tokens:
                buf, buf_toks = [para], single_toks
            else:
                # Truncate very long single paragraph cleanly on token boundary
                chunks.append((chunk_idx, para, single_toks[:max_tokens]))
                chunk_idx += 1
                buf, buf_toks = [], []
        else:
            buf.append(para)
            buf_toks = toks
            if len(buf_toks) >= min_tokens:
                chunks.append((chunk_idx, candidate, buf_toks))
                chunk_idx += 1
                buf, buf_toks = [], []

    rng = random.Random(seed + 10_000)
    rng.shuffle(chunks)
    if len(chunks) < n_anchor:
        raise RuntimeError(
            f"Only built {len(chunks)} WikiText anchor docs (requested {n_anchor})."
        )
    selected = chunks[:n_anchor]
    return [
        CPTDocument(
            doc_id=f"wikitext_anchor_{cid}",
            text=txt,
            tokens=toks,
            domain="anchor_eval",
        )
        for cid, txt, toks in selected
    ]


def load_goldilocks_datasets(
    encode_fn: Callable[[str], List[int]],
    *,
    n_train: int = 96,
    n_eval: int = 40,
    n_anchor: int = 24,
    levels: Sequence[str] = ("Level 4", "Level 5"),
    seed: int = 42,
    min_tokens: int = 64,
    max_tokens: int = 512,
    include_asy: bool = False,
    spike_noise_frac: float = 0.0,
) -> DatasetBundle:
    """Load strictly disjoint MATH train, MATH test, and WikiText-2 forgetting anchor splits."""
    ds_train = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
    ds_test = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="test")
    ds_wiki = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")

    train_docs = _select_math_docs(
        ds_train,
        encode_fn,
        domain="target_train",
        n_docs=n_train,
        levels=levels,
        seed=seed,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        include_asy=include_asy,
        spike_noise_frac=spike_noise_frac,
    )
    target_eval_docs = _select_math_docs(
        ds_test,
        encode_fn,
        domain="target_eval",
        n_docs=n_eval,
        levels=levels,
        seed=seed + 1,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        include_asy=include_asy,
        spike_noise_frac=0.0,  # Held-out target eval is always clean
    )
    anchor_eval_docs = _build_wikitext_anchors(
        ds_wiki,
        encode_fn,
        n_anchor=n_anchor,
        seed=seed + 2,
        min_tokens=128,
        max_tokens=384,
    )

    # Sanity-check strict disjointness by problem text & doc_id
    train_probs = {d.problem for d in train_docs if d.problem}
    eval_probs = {d.problem for d in target_eval_docs if d.problem}
    overlap = train_probs & eval_probs
    if overlap:
        raise RuntimeError(f"Found {len(overlap)} overlapping problems between train and eval!")

    return DatasetBundle(
        train_docs=train_docs,
        target_eval_docs=target_eval_docs,
        anchor_eval_docs=anchor_eval_docs,
        config={
            "target_dataset": "DigitalLearningGmbH/MATH-lighteval",
            "anchor_dataset": "Salesforce/wikitext:wikitext-2-raw-v1:validation",
            "n_train": n_train,
            "n_eval": n_eval,
            "n_anchor": n_anchor,
            "levels": list(levels),
            "seed": seed,
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
            "include_asy": include_asy,
            "spike_noise_frac": spike_noise_frac,
        },
    )
