"""Generate 3-panel summary figure for Experiment #3 (Goldilocks Surprisal-Gated CPT)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shared.surprisal import midtraining_token_weights

ARM_STYLES: Dict[str, Dict[str, Any]] = {
    "uniform": {"label": "Uniform (Std CPT)", "color": "#4B5563", "marker": "o", "ls": "--"},
    "hard_top": {"label": "Hard-Top (RHO-1)", "color": "#DC2626", "marker": "s", "ls": "-."},
    "pedagogical_low": {"label": "Pedagogical Low (PRL)", "color": "#2563EB", "marker": "^", "ls": ":"},
    "goldilocks_band": {"label": "Goldilocks Band", "color": "#059669", "marker": "D", "ls": "-"},
    "goldilocks_quantile": {"label": "Goldilocks Quantile", "color": "#D97706", "marker": "P", "ls": "-"},
}


def plot_goldilocks_summary(
    results: Dict[str, Any],
    surprisal_cache_path: Optional[Path],
    output_path: Path,
) -> Path:
    """Render 3-panel Goldilocks CPT figure:
    Panel A: Base token surprisal histogram + weighting curves
    Panel B: Pareto frontier — Target NLL improvement vs. Forgetting Anchor NLL drift
    Panel C: Mechanistic NLL delta broken down by Easy / Goldilocks / Spike token buckets
    """
    cfg = results["config"]
    low_nats = float(cfg["low_nats"])
    high_nats = float(cfg["high_nats"])
    kappa = float(cfg["kappa"])
    keep_frac = float(cfg["keep_frac"])

    # Load raw train surprisals if available; fallback to synthetic gamma-like display if absent
    flat_s: Optional[np.ndarray] = None
    if surprisal_cache_path is not None and surprisal_cache_path.exists():
        cache = json.loads(surprisal_cache_path.read_text())
        parts = [np.asarray(x, dtype=np.float64) for x in cache.get("surprisals", []) if len(x) > 0]
        if parts:
            flat_s = np.concatenate(parts)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Surprisal Histogram + Weighting Curves
    # ------------------------------------------------------------------
    ax_a = axes[0]
    x_max = 8.0
    xs = np.linspace(0.0, x_max, 400)
    if flat_s is not None and flat_s.size > 0:
        clipped = np.clip(flat_s, 0.0, x_max)
        ax_a.hist(
            clipped,
            bins=48,
            range=(0.0, x_max),
            density=True,
            color="#CBD5E1",
            edgecolor="#94A3B8",
            linewidth=0.5,
            alpha=0.85,
            label="Base token density",
        )
        ax_a.set_yscale("log")
        ax_a.set_ylim(1e-3, 10.0)
        hard_thresh = float(np.quantile(flat_s, 1.0 - keep_frac))
        margin = (1.0 - keep_frac) / 2.0
        q_lo = float(np.quantile(flat_s, margin))
        q_hi = float(np.quantile(flat_s, 1.0 - margin))
    else:
        hard_thresh = 1.0
        q_lo, q_hi = 0.1, 2.0

    ax_a.axvline(low_nats, color="#059669", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_a.axvline(high_nats, color="#DC2626", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_a.axvspan(low_nats, high_nats, color="#D1FAE5", alpha=0.25, zorder=0)
    ax_a.set_xlabel("Base-model token surprisal $s_t = -\\log p_0(x_t \\mid x_{<t})$ (nats)")
    ax_a.set_ylabel("Token density (log scale)", color="#475569")
    ax_a.set_xlim(0.0, x_max)
    ax_a.set_title("A. Surprisal Distribution & Weight Curves")

    ax_w = ax_a.twinx()
    ax_w.spines["top"].set_visible(False)
    # Unnormalized shapes (scaled to [0, 1]) for visual clarity
    curves = {
        "uniform": np.ones_like(xs),
        "hard_top": (xs >= hard_thresh).astype(np.float64),
        "pedagogical_low": midtraining_token_weights(
            xs, "pedagogical_low", high_nats=high_nats, kappa=kappa, normalize_mean_one=False
        ),
        "goldilocks_band": midtraining_token_weights(
            xs,
            "goldilocks_band",
            low_nats=low_nats,
            high_nats=high_nats,
            kappa=kappa,
            normalize_mean_one=False,
        ),
        "goldilocks_quantile": ((xs >= q_lo) & (xs <= q_hi)).astype(np.float64),
    }
    for arm_name in results["arms"]:
        if arm_name not in curves:
            continue
        st = ARM_STYLES.get(arm_name, {"label": arm_name, "color": "#111827", "ls": "-"})
        y = curves[arm_name]
        # Peak-normalize smooth curves to [0, 1] so shapes are immediately comparable
        ymax = float(np.max(y))
        if ymax > 0:
            y = y / ymax
        ax_w.plot(xs, y, label=st["label"], color=st["color"], linestyle=st["ls"], linewidth=2.0)

    ax_w.set_ylabel("Relative token weight (shape)", color="#111827")
    ax_w.set_ylim(-0.05, 1.18)
    ax_w.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Target NLL Gain vs. Forgetting Anchor NLL Drift (Pareto)
    # ------------------------------------------------------------------
    ax_b = axes[1]
    base = results["base_eval"]
    base_t = float(base["target_eval"]["token_mean_nll"])
    base_a = float(base["anchor_eval"]["token_mean_nll"])

    xs_drift = []
    ys_delta = []
    # Explicit per-arm annotation offsets to prevent label overlap on tight Pareto clusters
    label_offsets = {
        "uniform": (-10, 14, "right"),
        "hard_top": (10, -2, "left"),
        "pedagogical_low": (-10, 12, "right"),
        "goldilocks_band": (10, -14, "left"),
        "goldilocks_quantile": (10, 6, "left"),
    }
    for arm_name, arm_res in results["arms"].items():
        st = ARM_STYLES.get(arm_name, {"label": arm_name, "color": "#111827", "marker": "o"})
        drift = float(arm_res["anchor_eval"]["token_mean_nll"]) - base_a
        delta = float(arm_res["target_eval"]["token_mean_nll"]) - base_t
        xs_drift.append(drift)
        ys_delta.append(delta)
        ax_b.scatter(
            drift,
            delta,
            s=115,
            color=st["color"],
            marker=st["marker"],
            edgecolor="white",
            linewidth=1.2,
            zorder=4,
            label=st["label"],
        )
        acc_info = arm_res.get("accuracy_eval")
        acc_tag = f"\n({acc_info['accuracy']*100:.1f}% acc)" if acc_info else ""
        ox, oy, ha = label_offsets.get(arm_name, (8, 4, "left"))
        ax_b.annotate(
            f"{st['label'].split(' (')[0]}{acc_tag}",
            xy=(drift, delta),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.2,
            color=st["color"],
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.7, alpha=0.6),
        )

    ax_b.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax_b.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.set_xlabel("Forgetting Anchor NLL Drift (nats, lower = less forgetting)")
    ax_b.set_ylabel("Held-Out Target NLL Δ (nats, lower = better)")
    ax_b.set_title("B. Learning vs. Forgetting Pareto Frontier")

    if xs_drift and ys_delta:
        x_span = max(max(xs_drift) - min(xs_drift), 0.002)
        y_span = max(max(ys_delta) - min(ys_delta), 0.01)
        ax_b.set_xlim(min(0.0, min(xs_drift)) - 0.65 * x_span, max(xs_drift) + 0.85 * x_span)
        ax_b.set_ylim(min(ys_delta) - 0.35 * y_span, max(0.0, max(ys_delta)) + 0.18 * y_span)
    ax_b.text(
        0.03,
        0.04,
        "← Less forgetting / More learning ↓",
        transform=ax_b.transAxes,
        fontsize=8.0,
        color="#059669",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", alpha=0.9),
    )

    # ------------------------------------------------------------------
    # Panel C: Mechanistic Surprisal-Bucket NLL Deltas
    # ------------------------------------------------------------------
    ax_c = axes[2]
    bucket_keys = ["easy", "goldilocks", "spike"]
    bucket_labels = [
        f"Easy\n(<{low_nats:.1f} nats)",
        f"Goldilocks\n({low_nats:.1f}–{high_nats:.1f} nats)",
        f"Spike\n(>{high_nats:.1f} nats)",
    ]
    base_b = base["target_eval"]["buckets"]
    arm_names = list(results["arms"].keys())
    n_arms = max(1, len(arm_names))
    x_pos = np.arange(len(bucket_keys))
    bar_w = 0.78 / n_arms

    for idx, arm_name in enumerate(arm_names):
        arm_res = results["arms"][arm_name]
        st = ARM_STYLES.get(arm_name, {"label": arm_name, "color": "#111827"})
        b_arm = arm_res["target_eval"]["buckets"]
        deltas = [
            float(b_arm[bk]["mean_nll"]) - float(base_b[bk]["mean_nll"])
            for bk in bucket_keys
        ]
        offset = (idx - (n_arms - 1) / 2.0) * bar_w
        ax_c.bar(
            x_pos + offset,
            deltas,
            width=bar_w * 0.92,
            color=st["color"],
            alpha=0.88,
            label=st["label"],
        )

    ax_c.axhline(0.0, color="#334155", linewidth=1.0)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(bucket_labels)
    ax_c.set_ylabel("Held-Out NLL Δ vs. Base (nats, negative = better)")
    ax_c.set_title("C. Mechanistic NLL Gain by Surprisal Bucket")
    ax_c.legend(loc="best", fontsize=7.6, frameon=True, framealpha=0.92)

    model_short = str(cfg.get("model", "")).split("/")[-1]
    tok_train = results.get("token_counts", {}).get("train_active", 0)
    fig.suptitle(
        f"Goldilocks Surprisal-Gated Mid-Training ({model_short}, {tok_train:,} active MATH L4–5 tokens, "
        f"{cfg.get('epochs')} ep, mean(w)=1.0)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_clean_vs_noisy_pareto(
    clean_results: Dict[str, Any],
    noisy_results: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Render a compact 2-panel Clean (0% noise) vs. Noisy (5% alien spans) Pareto comparison."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=220)
    fig.patch.set_facecolor("white")

    nf_noisy = float(noisy_results.get("config", {}).get("dataset", {}).get("spike_noise_frac", 0.05))
    panels = [
        (axes[0], clean_results, "A. Clean Corpus (0% Alien Spikes)"),
        (axes[1], noisy_results, f"B. Noisy Corpus ({nf_noisy * 100:.0f}% Alien-Span Spikes)"),
    ]

    # Compute shared y-limits for fair direct visual comparison
    all_deltas = []
    for _, res, _ in panels:
        base_t = float(res["base_eval"]["target_eval"]["token_mean_nll"])
        for arm_res in res["arms"].values():
            all_deltas.append(float(arm_res["target_eval"]["token_mean_nll"]) - base_t)
    y_min = min(all_deltas) if all_deltas else -0.08
    y_max = max(0.0, max(all_deltas)) if all_deltas else 0.01
    y_span = max(y_max - y_min, 0.02)

    for ax, res, title in panels:
        base = res["base_eval"]
        base_t = float(base["target_eval"]["token_mean_nll"])
        base_a = float(base["anchor_eval"]["token_mean_nll"])

        points = []
        for arm_name, arm_res in res["arms"].items():
            drift = float(arm_res["anchor_eval"]["token_mean_nll"]) - base_a
            delta = float(arm_res["target_eval"]["token_mean_nll"]) - base_t
            acc_info = arm_res.get("accuracy_eval")
            acc = acc_info["accuracy"] if acc_info else None
            points.append((arm_name, drift, delta, acc))

        xs_drift = [p[1] for p in points]
        x_span = max(max(xs_drift) - min(xs_drift), 0.002) if xs_drift else 0.01

        # Sort by y so we can assign alternating left/right offsets cleanly without overlap
        points_sorted = sorted(points, key=lambda p: p[2])
        for idx, (arm_name, drift, delta, acc) in enumerate(points_sorted):
            st = ARM_STYLES.get(arm_name, {"label": arm_name, "color": "#111827", "marker": "o"})
            ax.scatter(
                drift,
                delta,
                s=125,
                color=st["color"],
                marker=st["marker"],
                edgecolor="white",
                linewidth=1.3,
                zorder=4,
                label=st["label"],
            )
            acc_tag = f"\n({acc * 100:.1f}% acc)" if acc is not None else ""
            # Deterministic non-overlapping offsets per arm
            arm_offsets = {
                "uniform": (-12, -22, "right"),
                "hard_top": (14, -18, "left"),
                "goldilocks_band": (-12, 18, "right"),
                "pedagogical_low": (14, 14, "left"),
                "goldilocks_quantile": (-14, -4, "right"),
            }
            ox, oy, ha = arm_offsets.get(arm_name, (12, 0, "left"))
            ax.annotate(
                f"{st['label'].split(' (')[0]}{acc_tag}",
                xy=(drift, delta),
                xytext=(ox, oy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.5,
                color=st["color"],
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.75, alpha=0.6),
            )

        ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.9)
        ax.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=0.9)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_xlabel("Forgetting Anchor NLL Drift (nats, lower = less forgetting)")
        ax.set_ylabel("Clean Held-Out Target NLL Δ (nats, lower = better)")
        ax.set_title(title)
        if xs_drift:
            ax.set_xlim(min(0.0, min(xs_drift)) - 0.70 * x_span, max(xs_drift) + 0.85 * x_span)
        ax.set_ylim(y_min - 0.28 * y_span, y_max + 0.16 * y_span)
        ax.text(
            0.03,
            0.04,
            "← Less forgetting / More learning ↓",
            transform=ax.transAxes,
            fontsize=8.0,
            color="#059669",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0", alpha=0.9),
        )

    cfg = noisy_results["config"]
    model_short = str(cfg.get("model", "")).split("/")[-1]
    fig.suptitle(
        f"Clean vs. Noisy Mid-Training Pareto Frontier ({model_short}, MATH L4–5, matched mean(w)=1.0)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_noise_crossover(
    sweep_results: List[tuple[float, Dict[str, Any]]],
    output_path: Path,
) -> Path:
    """Plot a 3-panel crossover curve across noise fractions {0%, 5%, 15%, 30%}."""
    sweep_sorted = sorted(sweep_results, key=lambda x: x[0])
    noise_pcts = [nf * 100.0 for nf, _ in sweep_sorted]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    arms_order = ["uniform", "hard_top", "pedagogical_low", "goldilocks_band", "goldilocks_quantile"]
    for arm_name in arms_order:
        st = ARM_STYLES.get(arm_name, {"label": arm_name, "color": "#111827", "marker": "o", "ls": "-"})
        xs, ys_target, ys_anchor, ys_gold = [], [], [], []
        for nf, res in sweep_sorted:
            if arm_name not in res.get("arms", {}):
                continue
            base = res["base_eval"]
            arm_res = res["arms"][arm_name]
            xs.append(nf * 100.0)
            ys_target.append(
                float(arm_res["target_eval"]["token_mean_nll"])
                - float(base["target_eval"]["token_mean_nll"])
            )
            ys_anchor.append(
                float(arm_res["anchor_eval"]["token_mean_nll"])
                - float(base["anchor_eval"]["token_mean_nll"])
            )
            ys_gold.append(
                float(arm_res["target_eval"]["buckets"]["goldilocks"]["mean_nll"])
                - float(base["target_eval"]["buckets"]["goldilocks"]["mean_nll"])
            )
        if not xs:
            continue
        kw = dict(
            color=st["color"],
            marker=st["marker"],
            linestyle=st.get("ls", "-"),
            linewidth=2.2,
            markersize=7.5,
            label=st["label"],
        )
        axes[0].plot(xs, ys_target, **kw)
        axes[1].plot(xs, ys_anchor, **kw)
        axes[2].plot(xs, ys_gold, **kw)

    titles = [
        "A. Clean Target NLL Δ (lower = better)",
        "B. Forgetting Anchor Drift (lower = less forgetting)",
        "C. Goldilocks Bucket (0.3–3.5 nats) NLL Δ",
    ]
    ylabels = [
        "Held-Out Target NLL Δ (nats)",
        "WikiText-2 Anchor NLL Drift (nats)",
        "Goldilocks-Bucket NLL Δ (nats)",
    ]
    for ax, title, yl in zip(axes, titles, ylabels):
        ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.9)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_xticks(noise_pcts)
        ax.set_xticklabels([f"{p:.0f}%" for p in noise_pcts])
        ax.set_xlabel("Corrupted / Alien-Span Noise in Training Corpus")
        ax.set_ylabel(yl)
        ax.set_title(title)

    axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, loc="best")

    first_res = sweep_sorted[0][1]
    cfg = first_res["config"]
    model_short = str(cfg.get("model", "")).split("/")[-1]
    tc_info = first_res.get("token_counts", {})
    n_tok = int(tc_info.get("train_active", tc_info.get("train_active_tokens", 0))) * int(cfg.get("epochs", 1))
    # Zoom y-limits cleanly on the 4 well-behaved arms + show goldilocks_quantile with note if out-of-range
    axes[0].set_ylim(-0.33, 0.05)
    axes[1].set_ylim(-0.03, 0.16)
    axes[2].set_ylim(-0.36, 0.05)
    axes[0].text(
        0.97, 0.96,
        "Note: Goldilocks Quantile\nstarts at +0.63 (0%) / +0.32 (5%)",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=7.8,
        color="#B45309", bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FCD34D", alpha=0.92),
    )
    fig.suptitle(
        f"Surprisal-Gated Mid-Training Noise Crossover ({model_short}, ~{n_tok:,} train toks/arm, matched mean(w)=1.0)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Goldilocks CPT experiment summary.")
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--compare-clean", type=Path, default=None, help="Optional clean results.json for 2-panel Pareto comparison")
    p.add_argument("--noise-sweep", type=Path, nargs="+", default=None, help="List of results.json files across noise fractions")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.noise_sweep:
        sweep = []
        for rp in args.noise_sweep:
            r = json.loads(rp.read_text())
            nf = float(r.get("config", {}).get("dataset", {}).get("spike_noise_frac", 0.0))
            sweep.append((nf, r))
        plot_noise_crossover(sweep, args.out)
    elif args.compare_clean is not None:
        assert args.results is not None
        results = json.loads(args.results.read_text())
        clean_res = json.loads(args.compare_clean.read_text())
        plot_clean_vs_noisy_pareto(clean_res, results, args.out)
    else:
        assert args.results is not None
        results = json.loads(args.results.read_text())
        cache_path = args.cache or (args.results.parent / "surprisal_cache.json")
        plot_goldilocks_summary(results, cache_path, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
