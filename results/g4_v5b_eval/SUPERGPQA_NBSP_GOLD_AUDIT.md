# `SuperGPQA-Hard-Test` Non-Breaking Space (`\xa0`) & Gold-Key Corruption Audit

Cross-benchmark inspection of `results/g4_v5b_eval/v5b_paths_meta.jsonl` (`supergpqa_hard_test`, `n = 250`, `Qwen/Qwen4-35B-A3B-FP8`, `k = 8`) reveals a `36.82 pp` accuracy cliff correlated with HTML-scrape non-breaking spaces (`\xa0`) in the question or options:

| Subgroup | `n` | `avg@1` | `Oracle@8` | Unanimous Wrong (`0/8`) |
|---|---:|---:|---:|---:|
| `has_nbsp` | `40` | `25.62%` | `32.50%` | `67.50%` |
| `no_nbsp` | `210` | `62.44%` | `75.24%` | `24.76%` |

## Manually Verified Unanimous-Wrong STEM Items (`6/6` Incorrect Upstream Gold Keys)

On all 6 inspected items below, `Qwen/Qwen4-35B-A3B-FP8` selected the physically/chemically correct option `8/8` times while the dataset gold key is provably incorrect:

1. **`sg_test_19263`** (`has_nbsp=True`): Static friction on a block at rest on an incline ($\mu = \tan\alpha > \tan\theta$) is $mg\sin\theta$ (**`F`**, Qwen4 `8/8`), not $mg\sin\alpha$ (gold **`J`**).
2. **`sg_test_12376`** (`has_nbsp=False`): Gravitational power on a sliding chain ($M=9\text{ kg}, L=10\text{ m}$) when $x = L/3$ is $(Mg/3)\sqrt{g(L/3)^2/L} = 100\text{ W}$ (**`I`**, Qwen4 `8/8`), not `300 W` (gold **`H`**).
3. **`sg_test_12735`** (`has_nbsp=True`): Hess's law for $\mathrm{Fe_2O_3 + CO \to 2FeO + CO_2}$ yields $-26.8 - 2(-16.5) = +6.2\text{ kJ}$ (**`B`**, Qwen4 `8/8`), not `-43.3 kJ` (gold **`F`**).
4. **`sg_test_19216`** (`has_nbsp=True`): For $3\mathrm{Mn}^{2+} \to \mathrm{Mn} + 2\mathrm{Mn}^{3+}$, $E^\circ = -1.18 + (-1.51) = -2.69\text{ V}$ (non-spontaneous, **`E`**, Qwen4 `8/8`), not `-4.18 V and yes` (gold **`I`**).
5. **`sg_test_7860`** (`has_nbsp=False`): Spherical neutron flux finite at $r=0$ requires $\sinh(r/L)/r$ (**`B`**, Qwen4 `8/8`), not $\cosh(r/L)/r$ which diverges as $r \to 0$ (gold **`E`**).
6. **`sg_test_6015`** (`has_nbsp=True`): For $\mathrm{NaA}$ with $\kappa = 80\times 10^{-5}\ \Omega^{-1}\mathrm{cm}^{-1}$ at $0.01\text{ M}$, $\Lambda_m = 80\ \Omega^{-1}\mathrm{cm}^2\mathrm{mol}^{-1}$, so $\lambda^\infty_{\mathrm{A}^-} = 80 - 50 = 30.0\ \Omega^{-1}\mathrm{cm}^2\mathrm{mol}^{-1}$ (**`F`**, Qwen4 `8/8`), not `76.2 × 10^-5` (gold **`H`**).

*Raw `v5b_paths_meta.jsonl` and `v5b_metrics.json` were NOT modified; this audit is reported separately alongside raw metrics.*
