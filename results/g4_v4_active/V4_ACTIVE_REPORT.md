# Qwen4-Active-PGR v4 Report (NVIDIA RTX PRO 6000 Blackwell Server Edition)

## Track 1: Reasoning (Adaptive Stopping + Symmetric Prosecutor + Python/SymPy)

| Benchmark | n | Disagree | CoT@1 | Adapt-C3 (saved) | Adapt-OOF (saved) | MV@k | Prosec-Text | Prosec+Py | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aime24_25 | 60 | 36 | 70.0% | 86.7% (22%) | 86.7% (29%) | 86.7% | 86.7% | 86.7% | 90.0% |
| gpqa_diamond | 198 | 54 | 82.8% | 86.4% (43%) | 85.9% (48%) | 86.4% | 85.9% | 85.9% | 93.9% |

## Track 2: BigCodeBench Zero-Leak EFIR

- **n=80** | valid smoke avg=2.66/2.81 | repair triggered=6.2%
- CoT@1: `53.8%` | Syntax-Gated Pass@1: `48.8%` | EFIR R0: `52.5%` | EFIR R1: `52.5%` | EFIR R2: `52.5%` | Init/Post Oracle: `58.8% -> 58.8%`
- EFIR R2 vs SP1: `Δ=+3.8 pp`, 95% CI `[-2.5, +10.0]`, McNemar `p=0.453`

## Track 3: healthbench_hard Length-Controlled RDVM

- **n=80** | RDVM/CoT@1 length ratio: `1.56x` | Swapped pairwise: `{'rdvm_win': 0, 'cot1_win': 0, 'tie_or_pos_bias': 1, 'parse_fail': 79}`
| Arm | Clipped Score | Unclipped | Pos Recall | Neg Violation | Avg Words |
|---|---:|---:|---:|---:|---:|
| cot1 | 45.5% | 45.0% | 65.8% | 37.3% | 964 |
| best_of_m | 46.0% | 45.2% | 65.3% | 35.9% | 935 |
| rdvm | 45.5% | 44.7% | 69.6% | 47.3% | 1505 |
- RDVM vs CoT@1: `Δ=-0.0 pp`, 95% CI `[-5.2, +5.1]`, sign `p=0.464`
