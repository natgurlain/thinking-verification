"""Generate matplotlib plots and MORNING_REPORT.md from metrics JSON."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_pareto(metrics: dict, out_png: Path) -> None:
    benches = metrics["benchmarks"]
    n = len(benches)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.4), squeeze=False)
    k_vals = [str(k) for k in metrics["k_values"]]

    for ax, (bname, br) in zip(axes[0], sorted(benches.items())):
        # CoT single point
        cot = br["baselines"]["cot"]
        ax.scatter([cot["avg_tokens"]], [cot["acc"] * 100], marker="*", s=160, c="black", label="CoT (greedy)", zorder=5)

        def _line(curve: dict, label: str, style: str, color: str):
            xs = [curve[k]["avg_tokens"] for k in k_vals if k in curve]
            ys = [curve[k]["acc"] * 100 for k in k_vals if k in curve]
            ax.plot(xs, ys, style, color=color, label=label, linewidth=1.8, markersize=4.5)

        _line(br["baselines"]["mv"], "Majority Vote (k=1..8)", "--o", "#7f8c8d")
        _line(br["baselines"]["cwsc"], "CW-SC (k=1..8)", "--s", "#e67e22")
        _line(br["pgr_untrained"], "PGR (untrained)", "-^", "#2980b9")
        _line(br["pgr_temp_scaled"], "PGR (temp-scaled)", ":D", "#16a085")
        if "pgr_trained" in br:
            _line(br["pgr_trained"], "PGR (trained LoRA)", "-o", "#8e44ad")

        ax.set_title(f"{bname} (n={br['n']})")
        ax.set_xlabel("Avg generated tokens / question")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Qwen4-35B-A3B (UD-IQ4_XS, non-thinking): Accuracy vs Token Budget")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_reliability(metrics: dict, out_png: Path) -> None:
    benches = metrics["benchmarks"]
    n = len(benches)
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 7.6), squeeze=False)

    for col, (bname, br) in enumerate(sorted(benches.items())):
        for row, (sig, title_lbl) in enumerate([("ans", "Answer Probability"), ("path", "Path Probability")]):
            ax = axes[row][col]
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.0, label="Perfect")

            def _draw(cal: dict, label: str, color: str, marker: str):
                bins = [b for b in cal[f"{sig}_bins"] if b["count"] > 0]
                if not bins:
                    return
                xs = [b["conf"] for b in bins]
                ys = [b["acc"] for b in bins]
                ece = cal[f"{sig}_ece"]
                auc = cal[f"{sig}_auroc"]
                auc_s = f"{auc:.2f}" if auc is not None else "n/a"
                ax.plot(xs, ys, f"-{marker}", color=color, linewidth=1.6, label=f"{label} (ECE={ece:.3f}, AUC={auc_s})")

            _draw(br["calib_untrained"], "Untrained", "#2980b9", "^")
            _draw(br["calib_temp_scaled"], "Temp-Scaled", "#16a085", "s")
            if "calib_trained" in br:
                _draw(br["calib_trained"], "Trained LoRA", "#8e44ad", "o")

            ax.set_title(f"{bname} — {title_lbl}")
            ax.set_xlabel("Predicted confidence")
            ax.set_ylabel("Empirical accuracy")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Calibration Reliability Diagrams (10 Equal-Width Bins)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def write_markdown_report(metrics: dict, out_md: Path, pareto_png: Path, rel_png: Path, notes: dict) -> None:
    k_max = str(max(metrics["k_values"]))
    lines = [
        "# Qwen4-35B-A3B Probability-Guided Reasoning (PGR) — Overnight Report",
        "",
        "**Paper:** *Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm* (arXiv:2612.29759)",
        "**Model:** `Qwen4-35B-A3B-UD-IQ4_XS` (local llama.cpp v1.1.1 on RTX 3090 24 GB, non-thinking mode)",
        "",
        "## 1. Fixed-Budget Results (k = " + k_max + ")",
        "",
        "| Benchmark | n | CoT (tok) | MV@" + k_max + " (tok) | CW-SC@" + k_max + " (tok) | PGR Untrained (tok) | PGR Temp-Scaled (tok) | PGR Trained LoRA (tok) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bname, br in sorted(metrics["benchmarks"].items()):
        cot = br["baselines"]["cot"]
        mv = br["baselines"]["mv"][k_max]
        cw = br["baselines"]["cwsc"][k_max]
        pu = br["pgr_untrained"][k_max]
        pt_s = br["pgr_temp_scaled"][k_max]
        tr_cell = "—"
        if "pgr_trained" in br:
            pt = br["pgr_trained"][k_max]
            tr_cell = f"{pt['acc']*100:.1f}% ({pt['avg_tokens']:.0f})"
        lines.append(
            f"| {bname} | {br['n']} | {cot['acc']*100:.1f}% ({cot['avg_tokens']:.0f}) | "
            f"{mv['acc']*100:.1f}% ({mv['avg_tokens']:.0f}) | {cw['acc']*100:.1f}% ({cw['avg_tokens']:.0f}) | "
            f"{pu['acc']*100:.1f}% ({pu['avg_tokens']:.0f}) | {pt_s['acc']*100:.1f}% ({pt_s['avg_tokens']:.0f}) | {tr_cell} |"
        )

    lines.extend([
        "",
        "## 2. Calibration Metrics (ECE ↓, AUROC ↑)",
        "",
        "| Benchmark | Variant | Ans ECE | Ans AUROC | Path ECE | Path AUROC |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for bname, br in sorted(metrics["benchmarks"].items()):
        for label, key in [
            ("Untrained", "calib_untrained"),
            ("Temp-Scaled", "calib_temp_scaled"),
            ("Trained LoRA", "calib_trained"),
        ]:
            if key not in br:
                continue
            c = br[key]
            aa = f"{c['ans_auroc']:.3f}" if c["ans_auroc"] is not None else "n/a"
            pa = f"{c['path_auroc']:.3f}" if c["path_auroc"] is not None else "n/a"
            lines.append(f"| {bname} | {label} | {c['ans_ece']:.3f} | {aa} | {c['path_ece']:.3f} | {pa} |")

    lines.extend([
        "",
        "## 3. PGR Action Breakdown (k = " + k_max + ")",
        "",
        "| Benchmark | Variant | t=0 Exit | Avg Succeed | Avg Fail | Avg Full | Absent Recovery |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for bname, br in sorted(metrics["benchmarks"].items()):
        for label, key in [("Untrained", "pgr_untrained"), ("Trained LoRA", "pgr_trained")]:
            if key not in br:
                continue
            s = br[key][k_max]
            lines.append(
                f"| {bname} | {label} | {s['t0_exit_frac']*100:.1f}% | {s['avg_succeed']:.2f} | "
                f"{s['avg_failed']:.2f} | {s['avg_full']:.2f} | {s['absent_recovery']*100:.1f}% |"
            )

    lines.extend([
        "",
        "## 4. Plots",
        "",
        f"![Accuracy vs Token Budget]({pareto_png.name})",
        "",
        f"![Calibration Reliability Diagrams]({rel_png.name})",
        "",
        "## 5. Controlled Deviations from Paper (arXiv:2612.29759)",
        "",
        "- **Full-prefix readout LoRA vs token-gated LoRA:** Because `llama-server` flushes the hybrid KV/recurrent cache on non-aLoRA scale toggles and Unsloth forbids `aLoRA`, we ran Pass 1 (gen, LoRA OFF, MTP ON), Pass 2 (readout, LoRA OFF, MTP OFF), and Pass 3 (readout, LoRA globally ON, MTP OFF). Training matched Pass 3 identically (LoRA active on the full readout input).",
        "- **Quantization:** Trained and served on `UD-IQ4_XS` (4-bit GGUF) instead of BF16/FP8.",
        "- **Budget & scale:** Pilot offline replay on `k=8` sampled paths, checkpoints `{0, 256, 512, 1024, T}`, and disjoint pilot calibration rollouts (`4` paths/question on MATH-lighteval train, GSM8K train, and `cais/mmlu` auxiliary_train; 13-gram deduped against all eval sets).",
        "- **Pre-reasoning step:** Offline replay evaluates `t=0` early-exit (charging quick-answer tokens for open-ended tasks) rather than prompt-level distractor pruning `C -> C'`.",
        "",
    ])
    if notes:
        lines.append("## 6. Run Metadata")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(notes, indent=2))
        lines.append("```")

    out_md.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--copy-to-artifact", default=None)
    p.add_argument("--notes-json", default=None)
    args = p.parse_args()

    metrics = json.loads(Path(args.metrics).read_text())
    notes = json.loads(Path(args.notes_json).read_text()) if args.notes_json and Path(args.notes_json).exists() else {}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pareto_png = out_dir / "pgr_pareto.png"
    rel_png = out_dir / "pgr_reliability.png"
    out_md = out_dir / "MORNING_REPORT.md"

    plot_pareto(metrics, pareto_png)
    plot_reliability(metrics, rel_png)
    write_markdown_report(metrics, out_md, pareto_png, rel_png, notes)
    print(f"Wrote {out_md}, {pareto_png}, {rel_png}")

    if args.copy_to_artifact:
        art_dir = Path(args.copy_to_artifact)
        art_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pareto_png, art_dir / pareto_png.name)
        shutil.copy2(rel_png, art_dir / rel_png.name)
        art_md = art_dir / "pgr_qwen4_morning_report.md"
        txt = out_md.read_text()
        txt = txt.replace(f"({pareto_png.name})", f"({art_dir / pareto_png.name})")
        txt = txt.replace(f"({rel_png.name})", f"({art_dir / rel_png.name})")
        art_md.write_text(txt)
        print(f"Copied report + plots to artifact dir {art_dir}")


if __name__ == "__main__":
    main()
