"""Hard dollar-budget guard and token accounting using live Tinker pricing."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


class BudgetExceededError(RuntimeError):
    """Raised before issuing a Tinker call that would exceed max_usd."""


@dataclass(frozen=True)
class ModelRates:
    """USD per 1,000,000 tokens for each Tinker meter."""

    tinker_id: str
    prefill: float
    cached_prefill: float
    sample: float
    train: float


# Snapshot from https://tinker-docs.thinkingmachines.ai/tinker/models.json (Dec 2026)
MODEL_RATES: Dict[str, ModelRates] = {
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": ModelRates(
        "thinkingmachines/Inkling-2-Mini:peft:65536:free", 0.0, 0.0, 0.0, 0.0
    ),
    "thinkingmachines/Inkling-2-Mini": ModelRates(
        "thinkingmachines/Inkling-2-Mini", 0.15, 0.015, 0.50, 0.75
    ),
    "thinkingmachines/Inkling-2-Mini-Base": ModelRates(
        "thinkingmachines/Inkling-2-Mini-Base", 0.15, 0.015, 0.50, 0.75
    ),
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ModelRates(
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", 0.184, 0.0368, 0.495, 0.44
    ),
    "Qwen/Qwen4-35B-A3B": ModelRates(
        "Qwen/Qwen4-35B-A3B", 0.12, 0.012, 0.96, 0.65
    ),
    "Qwen/Qwen3.5-4B": ModelRates(
        "Qwen/Qwen3.5-4B", 0.10, 0.02, 0.50, 0.737
    ),
    "Qwen/Qwen3.5-9B": ModelRates(
        "Qwen/Qwen3.5-9B", 0.30, 0.06, 0.807, 1.463
    ),
    "openai/gpt-oss-120b": ModelRates(
        "openai/gpt-oss-120b", 0.33, 0.066, 0.84, 0.737
    ),
}


def get_rates(model_id: str) -> ModelRates:
    if model_id in MODEL_RATES:
        return MODEL_RATES[model_id]
    raise KeyError(
        f"Unknown model_id {model_id!r}. Add its live rates from "
        "https://tinker-docs.thinkingmachines.ai/tinker/models.json to shared/budget.py"
    )


@dataclass
class BudgetTracker:
    """Tracks estimated USD spend across meters and enforces a hard cap."""

    model_id: str
    max_usd: float
    log_path: Optional[Path] = None
    tokens: Dict[str, int] = field(
        default_factory=lambda: {"prefill": 0, "cached_prefill": 0, "sample": 0, "train": 0}
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.rates = get_rates(self.model_id)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def estimate_cost(self, meter: str, n_tokens: int) -> float:
        rate = getattr(self.rates, meter)
        return (n_tokens / 1_000_000.0) * rate

    @property
    def spent_usd(self) -> float:
        return sum(self.estimate_cost(m, n) for m, n in self.tokens.items())

    def check_and_record(self, meter: str, n_tokens: int, note: str = "") -> float:
        if meter not in self.tokens:
            raise ValueError(f"Unknown meter: {meter}")
        with self._lock:
            added = self.estimate_cost(meter, n_tokens)
            projected = self.spent_usd + added
            if projected > self.max_usd + 1e-9:
                raise BudgetExceededError(
                    f"Projected spend ${projected:.4f} exceeds cap ${self.max_usd:.4f} "
                    f"(meter={meter}, n_tokens={n_tokens}, model={self.model_id})"
                )
            self.tokens[meter] += int(n_tokens)
            if self.log_path is not None:
                entry = {
                    "ts": time.time(),
                    "model_id": self.model_id,
                    "meter": meter,
                    "n_tokens": int(n_tokens),
                    "added_usd": added,
                    "total_usd": self.spent_usd,
                    "note": note,
                }
                with self.log_path.open("a") as f:
                    f.write(json.dumps(entry) + "\n")
            return self.spent_usd

    def summary(self) -> dict:
        with self._lock:
            return {
                "model_id": self.model_id,
                "max_usd": self.max_usd,
                "spent_usd": round(self.spent_usd, 6),
                "tokens": dict(self.tokens),
            }
