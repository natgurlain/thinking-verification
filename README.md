# Why Verifiers Rarely Beat Majority Vote on Thinking Models

Code, archived evaluation summaries, unit tests, figures, and LaTeX source for:

> **Why Verifiers Rarely Beat Majority Vote on Thinking Models: Evaluation Traps, Correlated Judges, and Break-Even Boundaries**  
> Nat Gurlain (January 2027)

## Plain-English Summary

Reasoning models improve on hard math and science problems when you sample several thinking traces and take a majority vote. Verifiers try to beat majority voting by stopping early, picking the best trace, or asking a judge model to break ties—but standard benchmarks make verifiers look much stronger than they are.

This repository packages all diagnostics, mathematical theory, grading/evaluation code, and the locked 430-question three-model study (`Clean-430`: 100 BeyondAIME, 120 Omni-MATH Hard, 210 SuperGPQA-Hard) spanning **Qwen4-35B-A3B** (3B active MoE), **Qwen3-32B** (dense), and **Magistral-24B** (dense):

1. **Three evaluation traps:** Pooling traces across questions inflates AUROC by `0.22–0.24` on GPQA-Diamond (pure trace length alone drops from `0.71–0.75` pooled to `0.56–0.68` within questions on `Clean-430`); unmatched greedy-vs-sampled baselines add `+2.0` to `+8.3 pp` from temperature alone; tight judge token limits cause `71%–74%` truncation and zero flips.
2. **Closed-form break-even boundaries for two-order judging:** Simple break-even rules show when correlated errors push a swapped-order judge into a dead zone where majority vote—or spending the same compute on extra samples—wins instead. Plugging each arm's own statistics back in gives an in-sample residual check (`r = 0.940`, `MAE = 1.13 pp`), whereas a 15-fold **leave-one-dataset-out (LODO)** out-of-sample test from the raw verdict JSONLs drops to `r = 0.378` (`MAE = 3.85 pp`, all 4 parameters) and `r = 0.202` (`MAE = 6.21 pp`, judge parameters only) because judge accuracy and correlation shift across domains.
3. **Three-model headline results:**

| Model | 1-Try / MV@8 / Any-of-8 | Early Stop (`Adapt-C3+Lock`) | `+4` Extra | Self-Judge (Cap) | Cross-Family Highlight |
|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B** (FP8) | `60.90 / 66.51 / 76.28` | `66.51` (`-40.0%` tok) | `66.51` | `67.21` full (`5W/2L`, `p=0.453`) / `66.98` strict (`4W/2L`, `p=0.688`, 12k) | Judged by Magistral (BA-100): `71.00%` (`16.07×` cost, `p=1.0`) |
| **Qwen3-32B** (FP8) | `50.76 / 55.35 / 67.44` | `55.35` (`-45.9%` tok) | `56.05` | `54.65` (20k; `2W/5L`, `p=0.453`) | Judged by Magistral: `54.88%` (`3W/5L`, `p=0.727`) |
| **Magistral-24B** (FP8) | `43.40 / 52.09 / 63.49` | `52.33` (`-34.6%` tok) | `53.02` | `53.26` (20k; `8W/3L`, `p=0.227`) | Judged by Qwen4: `53.72%` (`9W/2L`, **`p=0.0654`, not sig. at 5%**, `60.3%` trunc, `0.44×` cost) |

4. **BF16-vs-FP8 precision parity (`n = 50` BeyondAIME, `n = 30` pairs):** Discrete flip agreement is `83.3%` on both dense models alongside continuous log-odds drift (`r = 0.618` on Qwen3, `r = 0.429` and a `1.20`-logit slot-bias shift on Magistral); discrete accuracy comparisons on mixed pairs are underpowered on both models (`n = 13` pairs Qwen3, `n = 7` complete pairs Magistral) and not statistically significant.

## Repository Layout

```text
paper/
  main.tex                       # Full LaTeX manuscript (plain-English edition)
  common_style.tex               # Shared Chinchilla-inspired typography & callout boxes
  references.bib                 # Bibliography
  generate_figures.py            # Reproduces Figures 1–4 directly from results/
  figures/fig1..4.pdf            # Compiled vector figures
  paper1.pdf                     # Ready-to-read compiled PDF (22 pages)
  paper1_arxiv_source.tar.gz     # Self-contained arXiv upload tarball
scripts/
  verify_paper1_numbers.py       # Asserts every headline & table metric against results/
  run_tests.py                   # Runs all standalone unit-test functions in tests/
  build_paper.sh                 # Regenerates figures and rebuilds paper/paper1.pdf
qwen4_pgr_v5_dev.ipynb           # Thinking-budget pilot notebook (Run 5A)
qwen4_pgr_v5b_eval.ipynb         # Full Qwen4 Clean-470/Clean-430 evaluation notebook (Run 5B)
src/                             # Grading, early stopping, GenRM judging, metrics, offline re-grading
tests/                           # Unit tests covering core grading, PGR, Active-PGR, and v5/v5b
results/
  g4_master/                     # Final 3-model Clean-430 summary JSON, report & raw/ per-item JSONLs
    raw/                         # Per-item JSONLs for Qwen3, Magistral, Qwen4 BA-100, cross-family & BF16/FP8 (Qwen4 Clean-430 is in g4_v5b_eval/)
  g4_run2/                       # Legacy non-thinking PGR replication
  g4_v3_diag/                    # Trap 1 pooled vs. within-question AUROC diagnostics
  g4_v4_active/                  # Trap 2–3 temperature & truncation diagnostics
  g4_v5_dev/                     # Thinking-budget pilot (n = 400)
  g4_v5b_eval/                   # Full Qwen4 Run 5B summary, dedup/NBSP audits & compact JSONLs
```

## Quick Reproduction

Install lightweight Python dependencies (no GPU required for verification, tests, offline re-grading, or paper compilation):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. **Run all unit tests:**
   ```bash
   python3 scripts/run_tests.py
   ```
2. **Verify headline statistics, McNemar `p`-values, raw-JSONL LODO check, Prop. 4 diagnostic, and BF16/FP8 metrics:**
   ```bash
   python3 scripts/verify_paper1_numbers.py
   ```
3. **Regenerate all four figures and recompile `paper/paper1.pdf`** (requires `tectonic` or `pdflatex` + `bibtex`):
   ```bash
   bash scripts/build_paper.sh
   ```

## Citation

```bibtex
@misc{gurlain2027thinkingverifiers,
  author       = {Nat Gurlain},
  title        = {Why Verifiers Rarely Beat Majority Vote on Thinking Models: Evaluation Traps, Correlated Judges, and Break-Even Boundaries},
  year         = {2027},
  note         = {Preprint}
}
```

## License

MIT License — see [LICENSE](LICENSE).
