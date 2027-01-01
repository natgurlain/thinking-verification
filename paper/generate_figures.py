#!/usr/bin/env python3
"""Generate plain-English, publication-grade vector PDF figures for Paper 1.

Uses pure numpy + math + matplotlib (zero scipy dependency).
Reads real archived diagnostic and 3-model Clean-430 metrics directly from ../results/.
Figure 3 is a pure theoretical phase diagram from Propositions 4 and 5 (zero empirical data).
Figure 4 plots the in-sample symmetric-model diagnostic (Prop. 4) and Clean-430 accuracy across 3 models.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_pooled_vs_withinq() -> None:
    v3_path = REPO_ROOT / "results/g4_v3_diag/v3_metrics.json"
    v3 = json.loads(v3_path.read_text())

    scorer_order = [
        ("Untrained PGR Path", "Untrained\nconfidence"),
        ("CW-SC P(Yes)", "Self-rated\nP(Yes)"),
        ("Zero-Flush Frozen Probe (1638K)", "Linear probe\n(frozen states)"),
        ("Logprob-Tail Probe (9 feat)", "Tail log-prob\nprobe (9 feat.)"),
        ("Low-Rank r=8 LoRA (+val Platt)", "Trained LoRA\n(calibrated)"),
    ]
    benchmarks = [
        ("gpqa_diamond", "GPQA-Diamond\n(47 mixed of 198, 23.7%)"),
        ("aime24_25", "AIME 24+25\n(29 mixed of 60, 48.3%)"),
        ("bigcodebench", "BigCodeBench\n(34 mixed of 80, 42.5%)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0), sharey=True)
    c_pool = "#2b5c8f"
    c_within = "#d95f02"
    x = np.arange(len(scorer_order))
    w = 0.36

    for ax, (bkey, title) in zip(axes, benchmarks):
        adata = v3["benchmarks"][bkey]["auroc"]
        pooled = [adata[k]["pooled"] for k, _ in scorer_order]
        within = [adata[k]["within_q"] for k, _ in scorer_order]

        b1 = ax.bar(x - w / 2, pooled, width=w, color=c_pool, edgecolor="white", linewidth=0.5, label="Pooled AUROC (all pairs)", zorder=3)
        b2 = ax.bar(x + w / 2, within, width=w, color=c_within, edgecolor="white", linewidth=0.5, label="Within-question AUROC (mixed only)", zorder=3)
        ax.axhline(0.50, color="#666666", linestyle="--", linewidth=0.9, zorder=2, label="Random (0.50)")

        for xi, p, wv in zip(x, pooled, within):
            delta = wv - p
            y_top = max(p, wv) + 0.015
            col = "#b2182b" if delta < -0.05 else ("#2166ac" if delta > 0.02 else "#555555")
            ax.text(xi, y_top, f"{delta:+.3f}", ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")

        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in scorer_order], rotation=24, ha="right", fontsize=7.6)
        ax.set_ylim(0.40, 1.03)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("AUROC (higher = better ranking)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.01, "Numbers above bars show within-question minus pooled AUROC.", ha="center", fontsize=8.0, color="#444444")
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out = FIG_DIR / "fig1_pooled_vs_withinq.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def make_fig2_run4_pareto() -> None:
    v4_path = REPO_ROOT / "results/g4_v4_active/v4_metrics.json"
    v4 = json.loads(v4_path.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    panels = [
        ("gpqa_diamond", "GPQA-Diamond (n=198)", (79.5, 96.5), (0, 24500)),
        ("aime24_25", "AIME 24+25 (n=60)", (66.5, 93.0), (0, 34500)),
    ]

    for ax, (bkey, title, ylim, xlim) in zip(axes, panels):
        d = v4["track1_reasoning"][bkey]
        ks = sorted(int(k) for k in d["token_matched_mv"].keys())
        mv_tok = [d["token_matched_mv"][str(k)]["avg_tokens"] for k in ks]
        mv_acc = [100.0 * d["token_matched_mv"][str(k)]["acc"] for k in ks]

        ax.plot(mv_tok, mv_acc, "-o", color="#2b5c8f", linewidth=1.8, markersize=5, label="Majority vote, 1–8 tries (T=0.6)", zorder=3)
        for k, tx, ty in zip(ks, mv_tok, mv_acc):
            if k in (1, 5, 6, 8):
                if bkey == "gpqa_diamond":
                    offsets = {1: (0, 0.72), 5: (0, -1.65), 6: (0, 0.75), 8: (-400, 0.75)}
                else:
                    offsets = {1: (-1300, 0.90), 5: (-300, 0.85), 6: (0, -1.55), 8: (-300, 0.85)}
                dx, dy = offsets[k]
                ax.annotate(f"MV@{k}", (tx, ty), xytext=(tx + dx, ty + dy), fontsize=6.9, color="#2b5c8f", ha="center")

        # Greedy CoT@1
        cot_tok = d["cot"]["avg_tok"]
        cot_acc = 100.0 * d["cot"]["acc"]
        ax.scatter([cot_tok], [cot_acc], marker="X", s=85, color="#b2182b", zorder=5, label="Single greedy try (T=0)")

        # Temp gap arrow
        mv1_tok = d["token_matched_mv"]["1"]["avg_tokens"]
        mv1_acc = 100.0 * d["token_matched_mv"]["1"]["acc"]
        ax.annotate(
            "", xy=(mv1_tok, mv1_acc), xytext=(cot_tok, cot_acc),
            arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.2, ls="--"), zorder=4
        )
        mid_y = 0.5 * (cot_acc + mv1_acc)
        ax.text(max(cot_tok, mv1_tok) + 900, mid_y, f"Temperature\nalone: +{mv1_acc - cot_acc:.1f} pp", fontsize=6.9, color="#b2182b", va="center")

        # Adapt-C3
        c3_tok = d["adaptive_c3"]["avg_tokens"]
        c3_acc = 100.0 * d["adaptive_c3"]["acc"]
        ax.scatter([c3_tok], [c3_acc], marker="*", s=160, color="#1b9e77", edgecolor="black", linewidth=0.5, zorder=6, label="Simple early stop (Adapt-C3)")

        # Adapt-OOF k=2
        k2_tok = d["adaptive_oof_k2"]["avg_tokens"]
        k2_acc = 100.0 * d["adaptive_oof_k2"]["acc"]
        ax.scatter([k2_tok], [k2_acc], marker="D", s=55, color="#7570b3", edgecolor="black", linewidth=0.4, zorder=5, label="Learned early stop (k=2)")

        # Prosecutor (Text, w/ C3)
        pt_tok = d["prosecutor_text"]["avg_tok_with_c3"]
        pt_acc = 100.0 * d["prosecutor_text"]["acc"]
        ax.scatter([pt_tok], [pt_acc], marker="s", s=55, color="#e6ab02", edgecolor="black", linewidth=0.4, zorder=5, label="Debate judge + early stop\n(0 flips: 71–74% cut off)")

        # Oracle pass@8
        oracle = 100.0 * d["oracle_pass_k"]
        ax.axhline(oracle, color="#444444", linestyle=":", linewidth=1.2, label=f"Ceiling: any of 8 right ({oracle:.1f}%)")

        ax.set_title(title, pad=8)
        ax.set_xlabel("Mean total tokens per question")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v >= 1000 else "0"))
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.1)

    axes[0].set_ylabel("Accuracy (%)")
    plt.tight_layout()
    out = FIG_DIR / "fig2_run4_pareto.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def binom_pmf(n: int, k: int, p: float) -> float:
    return math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


def make_fig3_phase_diagram() -> None:
    """Exact theoretical (p_j, rho) phase diagrams from Propositions 4 and 5 (b = 0)."""
    pj = np.linspace(0.505, 0.96, 400)
    rho_min = -(1.0 - pj) / pj

    def rho_star(p_arr: np.ndarray, pi: float) -> np.ndarray:
        return ((1.0 - pi) * (p_arr ** 2) - pi * ((1.0 - p_arr) ** 2)) / ((2.0 * pi - 1.0) * p_arr * (1.0 - p_arr))

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), sharey=True)

    # Panel A: pi = 0.75 vs MV@k (Prop. 4)
    ax = axes[0]
    pi_a = 0.75
    rs_a = rho_star(pj, pi_a)
    rs_a_clip = np.clip(rs_a, -1.0, 1.0)

    ax.fill_between(pj, -1.0, rho_min, color="#d0d0d0", alpha=0.85, label="Impossible region")
    ax.fill_between(pj, np.maximum(rho_min, rs_a_clip), 1.0, color="#fddbc7", alpha=0.90, label="Dead zone (never beats MV@k)")
    ax.fill_between(pj, rho_min, np.maximum(rho_min, rs_a_clip), color="#d1e5f0", alpha=0.90, label="Beats majority vote")
    ax.plot(pj, rs_a_clip, color="#b2182b", linewidth=2.0, label=r"Dead-zone cutoff $\rho^*$")
    ax.plot(pj, rho_min, color="#555555", linewidth=1.1, linestyle="--")

    # Worked point: (p_j=0.70, rho*=11/21=0.524)
    p0_a = math.sqrt(pi_a) / (math.sqrt(pi_a) + math.sqrt(1.0 - pi_a))
    ax.scatter([0.70], [11 / 21], color="#b2182b", s=50, zorder=6, edgecolor="white", linewidth=0.7)
    ax.annotate(r"$p_j = 0.70$: fails if $\rho \geq 0.524$", (0.70, 11 / 21), xytext=(0.515, 0.78),
                fontsize=7.2, color="#7f0000", arrowprops=dict(arrowstyle="->", color="#7f0000", lw=0.9))
    ax.scatter([p0_a], [0.0], color="#2166ac", s=40, zorder=6, edgecolor="white", linewidth=0.6)
    ax.annotate("Independent judge\n" + r"needs $p_j > 0.634$", (p0_a, 0.0), xytext=(0.64, -0.26),
                fontsize=7.0, color="#2166ac", arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.8))
    ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")

    ax.set_title("A. Judge vs. majority vote\n(75% leader prior, no slot bias)", pad=8, fontsize=9.5)
    ax.set_xlabel(r"Single-call judge accuracy ($p_j$)")
    ax.set_ylabel(r"Agreement correlation on swapped order ($\rho$)")
    ax.set_xlim(0.505, 0.95)
    ax.set_ylim(-0.98, 1.0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # Panel B: 5-4 worked example (r=0.60, pi=0.60, m=4 -> MV@13) (Prop. 5)
    ax = axes[1]
    pi_b = 0.60
    p_plus = sum(binom_pmf(4, k, 0.60) for k in (3, 4))  # 0.4752
    p_minus = sum(binom_pmf(4, k, 0.60) for k in (0, 1))  # 0.1792
    delta_sc = 0.40 * p_plus - 0.60 * p_minus  # 0.08256

    rs_b = rho_star(pj, pi_b)
    rs_sc = rs_b - delta_sc / ((2.0 * pi_b - 1.0) * pj * (1.0 - pj))

    rs_b_clip = np.clip(rs_b, -1.0, 1.0)
    rs_sc_clip = np.clip(rs_sc, -1.0, 1.0)
    upper_dead = np.maximum(rho_min, rs_b_clip)
    upper_sc = np.maximum(rho_min, np.minimum(upper_dead, rs_sc_clip))

    ax.fill_between(pj, -1.0, rho_min, color="#d0d0d0", alpha=0.85, label="Impossible region")
    ax.fill_between(pj, upper_dead, 1.0, color="#fddbc7", alpha=0.90, label="Dead zone (never beats MV@9)")
    ax.fill_between(pj, upper_sc, upper_dead, color="#fee08b", alpha=0.85, label="Draw 4 more samples instead\n(beats MV@9, loses to MV@13)")
    ax.fill_between(pj, rho_min, upper_sc, color="#b8e186", alpha=0.88, label="Judge wins both")

    ax.plot(pj, rs_b_clip, color="#b2182b", linewidth=1.8, linestyle="-", label=r"Cutoff vs. MV@9 ($\rho^*$)")
    ax.plot(pj, rs_sc_clip, color="#1a9641", linewidth=2.0, linestyle="-", label=r"Cutoff vs. MV@13 ($\rho_{\mathrm{SC}}^*$)")
    ax.plot(pj, rho_min, color="#555555", linewidth=1.1, linestyle="--")
    ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")

    # Worked point: (p_j=0.65, rho_SC*=0.284)
    rho_sc_65 = float(rho_star(np.array([0.65]), pi_b)[0] - delta_sc / ((2 * pi_b - 1) * 0.65 * 0.35))
    ax.scatter([0.65], [rho_sc_65], color="#1a9641", s=55, zorder=6, edgecolor="white", linewidth=0.7)
    ax.annotate(rf"$p_j = 0.65$: loses to" + "\n" + rf"MV@13 if $\rho \geq {rho_sc_65:.3f}$", (0.65, rho_sc_65),
                xytext=(0.73, 0.02), fontsize=7.1, color="#005a28",
                arrowprops=dict(arrowstyle="->", color="#005a28", lw=0.9))

    ax.set_title("B. Judge vs. 4 extra samples on a 5–4 vote\n(60% per-trace accuracy, no slot bias)", pad=8, fontsize=9.5)
    ax.set_xlabel(r"Single-call judge accuracy ($p_j$)")
    ax.set_xlim(0.505, 0.95)
    ax.set_ylim(-0.98, 1.0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4)

    fig.suptitle("Theory only: when a swapped-order judge beats majority vote (no real data)", fontsize=10.0, y=1.01, color="#333333")
    plt.tight_layout()
    out = FIG_DIR / "fig3_phase_diagram.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def make_fig4_three_model_clean430() -> None:
    """Generate 3-model Clean-430 summary & Prop. 4 in-sample diagnostic figure from G4 JSON."""
    p1_path = REPO_ROOT / "results/g4_master/G4_PAPER1_COMPLETE_SUMMARY.json"
    p1 = json.loads(p1_path.read_text())["paper1"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25))

    # ---- Panel A: Prop. 4 Predicted vs Observed Close-Split Gain (pp) ----
    ax = axes[0]
    arms = [
        ("Qwen4 self\n(Clean-430, 12k cap)", p1["qwen4_clean430_ref"]["genrm_self_summary"]["overall"], "#2b5c8f", "o", (-14, -36), "center"),
        ("Qwen4 self (BeyondAIME, 20k cap)", p1["qwen4_ba100_regen_20k_genrm"]["genrm_self_summary"]["overall"], "#6baed6", "s", (10, -3), "left"),
        ("Qwen3 self (Clean-430, 20k cap)", p1["qwen3_32b_clean430"]["genrm_self_summary"]["overall"], "#d95f02", "o", (10, -3), "left"),
        ("Magistral self\n(Clean-430, 20k cap)", p1["magistral_clean430"]["genrm_self_summary"]["overall"], "#1b9e77", "o", (34, -68), "center"),
        ("Qwen3 → Magistral (Clean-430)", p1["cross_family_genrm"]["Qwen3-32B -> Magistral-24B (Clean-430)"]["overall"], "#e6ab02", "^", (10, 2), "left"),
        ("Qwen4 → Magistral\n(BeyondAIME)", p1["cross_family_genrm"]["Qwen4-35B -> Magistral-24B (BeyondAIME-100)"]["overall"], "#7570b3", "^", (10, 24), "left"),
        ("Magistral → Qwen4 (Clean-430)", p1["cross_family_genrm"]["Magistral-24B -> Qwen4-35B (Clean-430)"]["overall"], "#b2182b", "D", (-10, 28), "right"),
    ]

    xs = [float(g["theorem1"]["pred_close_gain_pp"]) for _, g, _, _, _, _ in arms]
    ys = [float(g["obs_close_gain_pp"]) for _, g, _, _, _, _ in arms]
    lim_lo = min(-4.0, min(xs + ys) - 1.0)
    lim_hi = max(7.0, max(xs + ys) + 1.2)

    # Shade quadrants: dead-zone agreement (both <= 0) vs positive gain (both > 0)
    ax.axvspan(lim_lo, 0, ymin=0, ymax=(0 - lim_lo) / (lim_hi - lim_lo), color="#fddbc7", alpha=0.35, zorder=0)
    ax.axvspan(0, lim_hi, ymin=(0 - lim_lo) / (lim_hi - lim_lo), ymax=1, color="#d1e5f0", alpha=0.35, zorder=0)
    ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(0.0, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#333333", linestyle=":", linewidth=1.2, label=r"Identity ($y = x$)", zorder=2)

    for label, g, color, marker, (dx, dy), ha in arms:
        px = float(g["theorem1"]["pred_close_gain_pp"])
        py = float(g["obs_close_gain_pp"])
        ax.scatter([px], [py], color=color, marker=marker, s=68, edgecolor="black", linewidth=0.5, zorder=5)
        ax.annotate(
            label, (px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.6, color="#222222", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=1, shrinkB=4),
        )

    mae = float(np.mean(np.abs(np.array(xs) - np.array(ys))))
    r_val = float(np.corrcoef(xs, ys)[0, 1])
    xs_clip = np.maximum(0.0, np.array(xs))
    mae_clip = float(np.mean(np.abs(xs_clip - np.array(ys))))
    r_clip = float(np.corrcoef(xs_clip, ys)[0, 1])
    ax.text(
        0.04, 0.94,
        (
            f"7 arms (in-sample fit)\n"
            f"Unclipped: r = {r_val:.3f}, MAE = {mae:.2f} pp\n"
            f"Clipped at 0: r = {r_clip:.3f}, MAE = {mae_clip:.2f} pp\n"
            f"Unclipped sign match: {sum((x>0)==(y>0) for x,y in zip(xs,ys))}/7"
        ),
        transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_title("A. Symmetric-Model Diagnostic (7 Arms, In-Sample)", pad=8, fontsize=9.2)
    ax.set_xlabel("Symmetric-model Prop. 4 diagnostic (unclipped, pp)")
    ax.set_ylabel("Observed gain over MV@8 on close votes (pp)")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0)

    # ---- Panel B: 3-Model Clean-430 Accuracy Comparison ----
    ax = axes[1]
    models = [
        ("Qwen4-35B-A3B\n(3B active, MoE, FP8)", p1["qwen4_clean430_ref"], None),
        ("Qwen3-32B\n(32.8B dense, FP8)", p1["qwen3_32b_clean430"], p1["cross_family_genrm"]["Qwen3-32B -> Magistral-24B (Clean-430)"]["overall"]),
        ("Magistral-24B\n(24B dense, FP8)", p1["magistral_clean430"], p1["cross_family_genrm"]["Magistral-24B -> Qwen4-35B (Clean-430)"]["overall"]),
    ]

    x = np.arange(len(models))
    w = 0.165
    mv8 = [100.0 * m[1]["stage0_summary"]["overall"]["mv_k"]["acc"] for m in models]
    c3 = [100.0 * m[1]["stage0_summary"]["overall"]["adapt_c3_lock"]["acc"] for m in models]
    mv12 = [100.0 * m[1]["extra_sc_summary"]["overall"]["by_m"]["4"]["acc"] for m in models]
    sgen = [100.0 * m[1]["genrm_self_summary"]["overall"]["acc"] for m in models]
    cgen = [None if m[2] is None else 100.0 * m[2]["acc"] for m in models]

    bars_mv = ax.bar(x - 2 * w, mv8, w, color="#4e79a7", edgecolor="white", linewidth=0.4, label="MV@8", zorder=3)
    bars_c3 = ax.bar(x - 1 * w, c3, w, color="#59a14f", edgecolor="white", linewidth=0.4, label="Early stop (Adapt-C3+Lock)", zorder=3)
    bars_m4 = ax.bar(x + 0 * w, mv12, w, color="#76b7b2", edgecolor="white", linewidth=0.4, label="MV@(8+4) extra samples", zorder=3)
    bars_sg = ax.bar(x + 1 * w, sgen, w, color="#f28e2b", edgecolor="white", linewidth=0.4, label="Self-judge", zorder=3)
    cg_x = [xi + 2 * w for xi, v in zip(x, cgen) if v is not None]
    cg_y = [v for v in cgen if v is not None]
    bars_cg = ax.bar(cg_x, cg_y, w, color="#e15759", edgecolor="white", linewidth=0.4, label="Cross-family judge", zorder=3)

    # Annotate token savings on Adapt-C3+Lock and exact cross-family highlight
    for xi, m in zip(x, models):
        s0 = m[1]["stage0_summary"]["overall"]
        sav = 100.0 * (1.0 - s0["adapt_c3_lock"]["raw_tokens"] / s0["mv_k"]["raw_tokens"])
        c3_val = 100.0 * s0["adapt_c3_lock"]["acc"]
        ax.text(xi - 1 * w, c3_val + 0.5, f"-{sav:.0f}%\ntok", ha="center", va="bottom", fontsize=6.0, color="#2e6b27", fontweight="bold")
        mv_val = 100.0 * s0["mv_k"]["acc"]
        ax.text(xi - 2 * w, mv_val + 0.5, f"{mv_val:.1f}", ha="center", va="bottom", fontsize=5.8, color="#2b4c70")
        sg_val = 100.0 * m[1]["genrm_self_summary"]["overall"]["acc"]
        ax.text(xi + 1 * w, sg_val + 0.5, f"{sg_val:.1f}", ha="center", va="bottom", fontsize=5.8, color="#a85a10")
        if m[2] is not None:
            cv = 100.0 * m[2]["acc"]
            ax.text(xi + 2 * w, cv + 0.5, f"{cv:.1f}", ha="center", va="bottom", fontsize=5.8, color="#a0282a", fontweight="bold")

    ax.text(0 + 2 * w, 46.8, "BA-100 only\n(not C430)", ha="center", va="bottom", fontsize=5.4, color="#555555")
    # Annotate Magistral judged by Qwen4 W/L
    mq = p1["cross_family_genrm"]["Magistral-24B -> Qwen4-35B (Clean-430)"]["overall"]
    ax.annotate(
        f"{mq['strict_21_wins']}W / {mq['strict_21_losses']}L\np = {mq['strict_21_mcnemar_p']:.4f}\n(not sig. at 5%)",
        xy=(2 + 2 * w, 100.0 * mq["acc"] + 2.3),
        xytext=(2 + 2 * w - 0.14, 62.0),
        fontsize=6.0, color="#a0282a", ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#a0282a", lw=0.8),
    )

    ax.set_title("B. Clean-430 Accuracy Across 3 Models (n = 430)", pad=8, fontsize=9.2)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=7.8)
    ax.set_ylim(45.0, 74.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, ncol=2)

    fig.text(
        0.5, -0.015,
        "Arrows in Panel A denote Generator → Judge. Self-judge caps: 12k tokens for Qwen4, 20k for Qwen3 and Magistral.",
        ha="center", fontsize=7.8, color="#444444",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 1])
    out = FIG_DIR / "fig4_three_model_clean430.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig1_pooled_vs_withinq()
    make_fig2_run4_pareto()
    make_fig3_phase_diagram()
    make_fig4_three_model_clean430()
