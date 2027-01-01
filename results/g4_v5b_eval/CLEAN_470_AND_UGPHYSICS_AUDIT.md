# Run 5B Clean 3-Benchmark Aggregate (`n = 470`) & `UGPhysics` Audit

**Model:** `Qwen/Qwen4-35B-A3B-FP8` (`g4_confirmatory`, `k = 8`, `max_think = 16384`, `skip_special_tokens = False`)  
**Archived raw zip contents:** all 8 files preserved unmodified alongside this audit (`run5b_manifest.json`, `dedup_report.json`, `v5b_metrics.json`, `V5B_EVAL_REPORT.md`, `v5b_summary.png`, `v5b_extra_sc.jsonl`, `v5b_genrm.jsonl`, `v5b_paths_meta.jsonl`).

## Clean 3-Benchmark Aggregate (`n = 470`)
Excludes the 80 ungraded `ugphysics` items (`BeyondAIME n=100` + `Omni-MATH Hard n=120` + `SuperGPQA-Hard-Test n=250`).

| Method | Clean `n=470` Acc | Raw Tok/Item | vs `MV@8` Tok |
|---|---:|---:|---:|
| `MV@8` | 59.36% | 61,752 | +0.0% |
| Lazy `Maj-Lock` | 59.36% | 49,341 | -20.1% |
| `ASC (0.95)` | 59.36% | 49,718 | -19.5% |
| `ESC (w=2)` | 58.94% | 32,353 | -47.6% |
| `LP-W-SC` | 58.72% | 61,752 | +0.0% |
| `Adapt-C3+Lock` | 59.15% | 37,140 | -39.9% |
| `Adapt-C3+Lock+GenRM` | 59.36% | 39,518 | -36.0% |
| `Full-GenRM (2,1)` | 59.79% | 65,455 | +6.0% |
| Extra SC `MV@(8+1)` | 58.72% | 64,251 | +4.0% |
| Extra SC `MV@(8+2)` | 58.94% | 66,747 | +8.1% |
| Extra SC `MV@(8+3)` | 59.15% | 69,210 | +12.1% |
| Extra SC `MV@(8+4)` | 59.57% | 71,720 | +16.1% |

## `ugphysics` (`n = 80`) Audit
- **Observed raw score in `V5B_EVAL_REPORT.md`:** `0.0%` (`avg@1 = 0.0%`, `Oracle@8 = 0.0%`, `CloseThink = 95.5%`, `Trunc = 4.7%`).
- **Root cause:** `80/80` upstream gold strings in `UGPhysics` are wrapped in `\boxed{...}` (`1/80` is an empty `\boxed{}`), which was not unwrapped prior to calling `answers_equivalent_v5`.
- **Re-check by unwrapping `\boxed{}` alone (no unit/prose parser):** `30/640` paths (`4.7%`), `10/80` (`12.5%`) `Oracle@8`.
- **Residual incompatibility:** Items frequently expect physics units, chained equalities (e.g., `P(S=0)=\frac{1}{4}=25%`, `e=\frac{M-M'}{M'}=\frac{M}{M'}-1`), or prose `Yes/No` justifications (e.g., `\text{Yes — the medium is dispersive...}` vs `Yes`). Kept un-patched and explicitly disclosed rather than applying an ad-hoc lenient grader post-hoc.
