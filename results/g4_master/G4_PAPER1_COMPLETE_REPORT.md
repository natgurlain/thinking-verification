# Unified Single-G4 3-Model Master Report (Paper 1 `Clean-430` + Paper 2 Long-Horizon Suite)

- **Run Phase:** `PAPER1_ONLY` | **Elapsed:** `1.02 h`
- **Engine Launches:** `1` | **Total KV Preemptions:** `239` | **Trimmed Calls:** `0`

## 1. Paper 1 — 3-Model Comparison on Locked `Clean-430` (`100 BeyondAIME + 120 Omni-MATH Hard + 210 Clean SuperGPQA`)

> **Accounting Note:** All 3 models run in uniform FP8 weights with full BF16 KV cache (plus 50-item `BeyondAIME` BF16 parity gates on `Qwen3-32B` and `Magistral-24B`). Archived `Qwen4-35B` Run 5B used `genrm_max_tokens=12,288` (`wall_accounting_unit=run5b_vllm_conc6_seq_sim_seconds`, `0` stored prompt tokens -> `Decode Tok = Raw Tok`), whereas `Qwen3-32B`, `Magistral-24B`, and `Qwen4` `BeyondAIME-100` regen use `genrm_max_tokens=20,480` and Fubini-integrated single-G4 GPU-seconds (`MV@8 Decode Tok` reported symmetrically below).

| Model (`Precision`, Active B) | `MV@8` Decode Tok | `avg@1` | `MV@8` | `O@8` | `Maj-Lock` | `Adapt-C3` | `MV@(8+4)` | Self `GenRM (2,1)` (Cap) | Pooled / Within-Q Len AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` (`FP8`, 3.0B) | `64952` | 60.90% | **66.51%** | 76.28% | 66.51% | 66.51% | 66.51% | **67.21% (`12k`)** | `0.711` / `0.561` |
| `Qwen3-32B` (`FP8`, 32.8B) | `94059` | 50.76% | **55.35%** | 67.44% | 55.35% | 55.35% | 56.05% | **54.65% (`20k`)** | `0.754` / `0.633` |
| `Magistral-Small-2509` (`FP8_PER_BLOCK`, 24.0B) | `94246` | 43.40% | **52.09%** | 63.49% | 52.09% | 52.33% | 53.02% | **53.26% (`20k`)** | `0.736` / `0.677` |

- **`Qwen4-35B` `BeyondAIME-100` Stage-2 Cap Ablation (`20k` vs Run 5B `12k`):** `MV@8 = 70.00%`, `MV@(8+4) = 72.00%`, `Full-GenRM (20k) = 69.00%` (`trunc = 85.2%` vs Run 5B `94.4%` at `12k`)

### Paper 1 Cross-Family Swapped `Full-GenRM (2, 1)` Jury Matrix

| Generator -> Judge | Scope (`n`) | Close `n` | Base `MV@8` | `MV@(8+4)` | Cross `GenRM` | `W/L` (`p`) | `p_j` (`p_j1`, `p_j2`) | `ρ` | `β_logit` | Trunc% |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `Qwen3-32B -> Magistral-24B (Clean-430)` | `430` | `103` | 55.35% | 56.05% | **54.88%** | `3W/5L` (`0.727`) | 0.583 (`0.65`, `0.44`) | 0.32 | `+0.20` | 8.7% |
| `Qwen4-35B -> Magistral-24B (BeyondAIME-100)` | `100` | `27` | 70.00% | 72.00% | **71.00%** | `2W/1L` (`1.000`) | 0.682 (`0.62`, `0.83`) | 0.29 | `+1.00` | 11.1% |
| `Magistral-24B -> Qwen4-35B (Clean-430)` | `430` | `141` | 52.09% | 53.02% | **53.72%** | `9W/2L` (`0.065`) | 0.840 (`0.89`, `0.71`) | 0.62 | `+0.14` | 60.3% |

### `Qwen3-32B` FP8 vs. BF16 Calibration Audit (`n=50` `BeyondAIME`, `k=2`)
- **Generation:** BF16 `avg@1 = 45.00%` vs. FP8 `avg@1 = 46.00%` (`MV@2`: `46.00%` vs `48.00%`)
- **Identical-Candidate Judge Parity (`n=30`):** Single-call agreement `78.3%`, `(2,1)` flip agreement `83.3%`, log-odds Pearson `r = 0.6178`

### `Magistral-24B` FP8 vs. BF16 Calibration Audit (`n=50` `BeyondAIME`, `k=2`)
- **Generation:** BF16 `avg@1 = 33.00%` vs. FP8 `avg@1 = 39.00%` (`MV@2`: `40.00%` vs `46.00%`)
- **Identical-Candidate Judge Parity (`n=30`):** Single-call agreement `68.0%`, `(2,1)` flip agreement `83.3%`, log-odds Pearson `r = 0.4286`
