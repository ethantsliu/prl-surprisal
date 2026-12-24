"""Publication/Twitter-ready summary figure for Experiment #4 (Pedagogical RL)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM_ORDER = [
    "base",
    "grpo",
    "grpo_dapo",
    "reinforce_pp",
    "naive_priv_sft",
    "prl_mean_gap",
    "prl_full",
]
ARM_LABELS = {
    "base": "Base",
    "grpo": "GRPO",
    "grpo_dapo": "GRPO\n(DAPO)",
    "reinforce_pp": "REINFORCE++\n(Batch Ctr)",
    "naive_priv_sft": "Naive Priv.\nSFT",
    "prl_mean_gap": "PRL\n(Mean Gap)",
    "prl_full": "PRL Full\n(Spike+Gate)",
}
ARM_COLORS = {
    "base": "#6c757d",
    "grpo": "#4c78a8",
    "grpo_dapo": "#3b528b",
    "reinforce_pp": "#7b68ee",
    "naive_priv_sft": "#e45756",
    "prl_mean_gap": "#f58518",
    "prl_full": "#2a9d8f",
}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_prl_summary(output_dir: Path, fig_path: Path | None = None) -> Path:
    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary.json in {output_dir}")
    summary = json.loads(summary_path.read_text())
    arms_data: Dict[str, Any] = summary.get("arms", {})
    present_arms = [a for a in ARM_ORDER if a in arms_data]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    fig.patch.set_facecolor("white")

    # ---- Panel A: Held-out Eval Accuracy (pass@1 & pass@4) ----
    ax = axes[0, 0]
    x = np.arange(len(present_arms))
    w = 0.36
    p1 = [100.0 * arms_data[a]["eval"]["pass_at_1"] for a in present_arms]
    p4 = [100.0 * arms_data[a]["eval"]["pass_at_4"] for a in present_arms]
    colors = [ARM_COLORS[a] for a in present_arms]

    bars1 = ax.bar(x - w / 2, p1, width=w, color=colors, edgecolor="#222", linewidth=0.7, label="pass@1")
    bars4 = ax.bar(
        x + w / 2, p4, width=w, color=colors, alpha=0.45, edgecolor="#222", linewidth=0.7, hatch="//", label="pass@4"
    )
    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b in bars4:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in present_arms])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, max(100.0, max(p4 + [50.0]) + 14.0))
    ax.set_title("A. Held-Out Math Accuracy (pass@1 & pass@4)")
    ax.legend(frameon=False, loc="upper left")

    # ---- Panel B: Privileged Leakage Rate (%) ----
    ax = axes[0, 1]
    demo_leaks = [
        100.0 * arms_data[a].get("demos", {}).get("demo_leak_rate", 0.0) for a in present_arms
    ]
    eval_leaks = [100.0 * arms_data[a]["eval"].get("eval_leak_rate", 0.0) for a in present_arms]
    b_d = ax.bar(x - w / 2, demo_leaks, width=w, color="#e45756", alpha=0.85, edgecolor="#222", linewidth=0.7, label="Teacher Demos")
    b_e = ax.bar(x + w / 2, eval_leaks, width=w, color="#72b7b2", alpha=0.9, edgecolor="#222", linewidth=0.7, label="Student Eval")
    for b in list(b_d) + list(b_e):
        h = b.get_height()
        if h > 0.05:
            ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in present_arms])
    ax.set_ylabel("Leak Rate (%) ↓")
    ax.set_ylim(0, max(20.0, max(demo_leaks + eval_leaks + [10.0]) + 10.0))
    ax.set_title("B. Privileged Information Leakage (Lower is Better)")
    ax.legend(frameon=False, loc="upper right")

    # ---- Panel C: Surprisal Spikes & Reachability on Demonstrations ----
    ax = axes[1, 0]
    demo_arms = [a for a in ["naive_priv_sft", "prl_mean_gap", "prl_full"] if a in arms_data and "demos" in arms_data[a]]
    if demo_arms:
        xd = np.arange(len(demo_arms))
        max_jumps = [arms_data[a]["demos"]["mean_max_d_jump"] for a in demo_arms]
        mean_jumps = [arms_data[a]["demos"]["mean_d_jump"] for a in demo_arms]
        g_jumps = [arms_data[a]["demos"]["mean_g_jump"] for a in demo_arms]

        bars_mj = ax.bar(
            xd - 0.18,
            max_jumps,
            width=0.34,
            color=[ARM_COLORS[a] for a in demo_arms],
            edgecolor="#222",
            linewidth=0.7,
            label="Mean Max Jump Spike (nats)",
        )
        bars_av = ax.bar(
            xd + 0.18,
            mean_jumps,
            width=0.34,
            color=[ARM_COLORS[a] for a in demo_arms],
            alpha=0.4,
            edgecolor="#222",
            linewidth=0.7,
            hatch="..",
            label="Mean Token Jump Gap (nats)",
        )
        for b, gj in zip(bars_mj, g_jumps):
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.25,
                f"{h:.2f}\n(G={gj:.2f})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        for b in bars_av:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xd)
        ax.set_xticklabels([ARM_LABELS[a] for a in demo_arms])
        ax.set_ylabel("Student Jump Gap $d_t^{\\mathrm{jump}}$ (nats) ↓")
        ax.set_ylim(0, max(6.0, max(max_jumps) + 2.5))
        ax.legend(frameon=False, loc="upper right")
    ax.set_title("C. Surprisal Spike Severity on Teacher Demos")

    # ---- Panel D: Verbosity / Surprisal-Hacking Trajectory & Eval Length ----
    ax = axes[1, 1]
    mg_steps = _load_jsonl(output_dir / "steps_prl_mean_gap.jsonl")
    pf_steps = _load_jsonl(output_dir / "steps_prl_full.jsonl")
    if mg_steps or pf_steps:
        if mg_steps:
            s_x = [s["step"] for s in mg_steps]
            ax.plot(
                s_x,
                [s["mean_demo_tokens"] for s in mg_steps],
                marker="o",
                linewidth=2.2,
                color=ARM_COLORS["prl_mean_gap"],
                label="PRL Mean-Gap: Demo Tokens",
            )
        if pf_steps:
            s_x = [s["step"] for s in pf_steps]
            ax.plot(
                s_x,
                [s["mean_demo_tokens"] for s in pf_steps],
                marker="s",
                linewidth=2.2,
                color=ARM_COLORS["prl_full"],
                label="PRL Full (Spike): Demo Tokens",
            )
        ax.set_xlabel("Teacher RL Step")
        ax.set_ylabel("Mean Demo Length (tokens)")
        ax.set_title("D. Surprisal-Hacking Check: Demo Length Over Teacher RL")
        ax.legend(frameon=False, loc="best")
    else:
        eval_lens = [arms_data[a]["eval"]["mean_tokens"] for a in present_arms]
        ax.bar(x, eval_lens, color=colors, edgecolor="#222", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a] for a in present_arms])
        ax.set_ylabel("Mean Completion Length (tokens)")
        ax.set_title("D. Held-Out Eval Completion Length")

    model_short = str(summary.get("model", "")).split("/")[-1]
    dataset_label = summary.get("dataset", "")
    cfg = summary.get("config", {})
    fig.suptitle(
        f"Experiment #4: Pedagogical RL & Surprisal-Hacking Stress Test\n"
        f"{model_short} | {dataset_label} | train={cfg.get('n_train', '?')}, eval={cfg.get('n_eval', '?')}, "
        f"steps={cfg.get('teacher_steps', '?')}, G={cfg.get('group_size', '?')}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out_fig = fig_path or (output_dir / "prl_summary.png")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    return out_fig


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Experiment #4 PRL summary figure")
    p.add_argument("--output-dir", type=Path, default=Path("runs/exp_prl_free"))
    p.add_argument("--fig-path", type=Path, default=None)
    args = p.parse_args()
    out = plot_prl_summary(args.output_dir, args.fig_path)
    print(f"Saved figure to {out}")


if __name__ == "__main__":
    main()
