# Run 5B Offline Symmetric Re-Graded Audit (Exact AST/SymPy Grader)

Raw archived JSONL files were **NOT** modified. Re-grading symmetrically evaluates **all** Stage 0, Stage 1, and Stage 2 baselines (`MV@8`, `Majority-Lock`, `ASC`, `ESC`, `Adapt-C3+Lock`, `MV@(8+1..4)` with corrected `stage1_wall_seconds`, `Full-GenRM`, `Full-GenRM` natural-only, and `Adapt-C3+Lock+GenRM`).
- Exact rational/integer SymPy expressions (`is_rational`) require exact algebraic zero (`sp.cancel(ea - eb) == 0`), eliminating floating-point `1e-30` relative-tolerance false positives (e.g., `omnimath_2479`: `9·2^{2011}` vs `36·2^{2009}+36`).
- LaTeX math thousands-separators `{,}` between digits are stripped (`omnimath_398`: `4{,}012{,}013{,}006{,}001` == `4012013006001`), and polynomial LHS powers (`x^2 = 4`) are rejected in `_extract_single_rhs`.
- Note: `v5b_paths_meta.jsonl` omits per-token `lp_feats` to keep repo artifacts compact, so exact vote ties break by `(non_truncated, first_seen_idx)` in offline replay (`1` tie-break item difference on `omnimath_4174`).
- **Path flips `0 → 1`:** `184`
- **Path flips `1 → 0` (regressions):** `0`

## 1. Primary Symmetric Accuracy & Stopping Table

| Scope (`n`) | Old `avg@1` | Regr. `avg@1` | Old `MV@8` | Regr. `MV@8` | Regr. `O@8` | Regr. `Maj-Lock` | Regr. `ASC` | Regr. `ESC` | Regr. `Adapt-C3` (Tok) | Regr. `MV@(8+2)` | Regr. `MV@(8+4)` | Regr. `GenRM` | Regr. `GenRM (Nat)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `beyondaime` (`100`) | 60.38% | **60.38%** | 70.00% | **70.00%** | **81.00%** | 70.00% | 70.00% | 70.00% | 71.00% (58297) | 71.00% | 73.00% | 71.00% | 70.00% |
| `omnimath_hard` (`120`) | 45.73% | **58.65%** | 50.00% | **64.17%** | **74.17%** | 64.17% | 64.17% | 64.17% | 65.00% (49037) | 64.17% | 65.00% | 65.83% | 65.00% |
| `supergpqa_hard_test` (`250`) | 56.55% | **56.55%** | 59.60% | **59.60%** | **68.40%** | 59.60% | 59.60% | 58.40% | 58.80% (22372) | 58.40% | 58.00% | 59.60% | 59.60% |
| `clean_470` (`470`) | 54.60% | **57.90%** | 59.36% | **62.98%** | **72.55%** | 62.98% | 62.98% | 62.34% | 62.98% (36823) | 62.55% | 62.98% | 63.62% | 63.19% |
| `ugphysics` (`80`) | 0.00% | **9.38%** | 0.00% | **12.50%** | **18.75%** | 12.50% | 12.50% | 12.50% | 12.50% (24341) | 10.00% | 10.00% | 7.50% | 7.50% |
| `overall_550` (`550`) | 46.66% | **50.84%** | 50.73% | **55.64%** | **64.73%** | 55.64% | 55.64% | 55.09% | 55.64% (35008) | 54.91% | 55.27% | 55.45% | 55.09% |

## 2. Stage 2 `Full-GenRM` Truncation, Position-Bias & Duplicate-Cluster Audit

| Scope | Close `n` | Dup `a1≡a2` | Mixed `(y1, y2)` | Trunc Call% | `W/L` (`p`) | `p_j` (`p_j1`, `p_j2`) | `ρ` | `b_slotA` | `β_logit` | `MV@8` Wall(s) | `MV@(8+4)` Wall(s) | `GenRM` Wall(s) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `beyondaime` | 27 | 0 | `(8, 6)` | 94.4% | `1W/0L` (`1.000`) | 0.679 (`0.938`, `0.333`) | 0.519 | `-0.056` | `+0.28` | 333.9 | 395.1 | 389.3 |
| `omnimath_hard` | 32 | 4 | `(7, 2)` | 45.3% | `2W/1L` (`1.000`) | 0.889 (`0.857`, `1.000`) | 1.000 | `-0.016` | `-0.02` | 286.4 | 335.3 | 324.1 |
| `supergpqa_hard_test` | 27 | 0 | `(12, 3)` | 74.1% | `1W/1L` (`1.000`) | 0.767 (`0.833`, `0.500`) | 0.452 | `-0.074` | `+1.21` | 190.6 | 213.3 | 211.1 |
| `clean_470` | 86 | 4 | `(27, 11)` | 69.8% | `4W/2L` (`0.688`) | 0.763 (`0.870`, `0.500`) | 0.571 | `-0.047` | `+0.46` | 245.5 | 283.1 | 277.8 |
| `ugphysics` | 58 | 2 | `(5, 1)` | 6.0% | `0W/4L` (`0.125`) | 0.167 (`0.200`, `0.000`) | 1.000 | `-0.034` | `+0.28` | 118.5 | 166.7 | 172.1 |
| `overall_550` | 144 | 6 | `(32, 12)` | 44.1% | `4W/6L` (`0.754`) | 0.682 (`0.766`, `0.458`) | 0.690 | `-0.042` | `+0.39` | 227.1 | 266.2 | 262.5 |

## 3. Sample Recovered False-Negative Items (`0 → 1`)
- `omnimath_314` (`omnimath_hard`): gold=`\[ 782 \]` vs pred=`782`
- `omnimath_3706` (`omnimath_hard`): gold=`n^2 + 2` vs pred=`n^{2}+2`
- `omnimath_4003` (`omnimath_hard`): gold=`\sqrt{2}` vs pred=`\dfrac{BT}{BM}=\sqrt{2}`
- `omnimath_100` (`omnimath_hard`): gold=`(2, 4, 6)` vs pred=`(x,y,z)=(2,4,6)`
- `omnimath_3686` (`omnimath_hard`): gold=`\binom{n-1}{2}` vs pred=`\dfrac{(n-1)(n-2)}{2}`
- `omnimath_1111` (`omnimath_hard`): gold=`4 p(p-1)` vs pred=`4p^2-4p`
- `omnimath_398` (`omnimath_hard`): gold=`4012013006001` vs pred=`4{,}012{,}013{,}006{,}001`
- `omnimath_433` (`omnimath_hard`): gold=`\boxed{16}` vs pred=`16`
- `omnimath_346` (`omnimath_hard`): gold=`\[ A = -7 \]` vs pred=`-7`
- `omnimath_311` (`omnimath_hard`): gold=`\[ 10^5 \]` vs pred=`100000`
- `omnimath_4174` (`omnimath_hard`): gold=`2, 6, 7` vs pred=`2,\ 6,\ 7`
- `omnimath_2479` (`omnimath_hard`): gold=`36 \cdot 2^{2009}+36` vs pred=`9\cdot 2^{2011} + 36`
- `omnimath_524` (`omnimath_hard`): gold=`2008!-1` vs pred=`P(2008) = 2008! - 1`
- `omnimath_1888` (`omnimath_hard`): gold=`\frac{2}{9}` vs pred=`\dfrac{[\triangle DME]}{[\triangle ABC]} = \dfrac{2}{9}`
- `omnimath_3585` (`omnimath_hard`): gold=`8282` vs pred=`8282 = 91^2+1`
