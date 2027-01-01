# Qwen4-35B-A3B FP8 PGR v2 Results (NVIDIA RTX PRO 6000 Blackwell Server Edition, k=8)

| Benchmark | n | CoT (tok) | MV@8 (tok) | CW-SC@8 (tok) | PGR Untrained (tok) | PGR Temp-Scaled OOF (tok) | PGR Trained LoRA (tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| aime24_25 | 60 | 53.3% (1878) | 70.0% (13739) | 68.3% (13739) | 70.0% (13109) | 68.3% (13617) | 70.0% (13706) |
| gsm8k | 80 | 95.0% (273) | 97.5% (2060) | 96.2% (2060) | 91.2% (1797) | 92.5% (1854) | 90.0% (1103) |
| math500 | 100 | 89.0% (701) | 93.0% (5301) | 93.0% (5301) | 86.0% (3520) | 92.0% (4323) | 85.0% (3444) |
| math500_L4_5 | 40 | 85.0% (1099) | 92.5% (8057) | 92.5% (8057) | 87.5% (6419) | 92.5% (7328) | 85.0% (6609) |
| mmlu_pro | 150 | 78.7% (597) | 82.7% (4799) | 82.0% (4799) | 83.3% (2504) | 84.0% (3674) | 83.3% (2091) |

## Calibration (ECE ↓, AUROC ↑)

| Benchmark | Variant | Ans ECE | Ans AUROC | Path ECE | Path AUROC |
|---|---|---:|---:|---:|---:|
| aime24_25 | Untrained | 0.163 | 0.630 | 0.211 | 0.676 |
| aime24_25 | Temp-Scaled (OOF) | 0.174 | 0.622 | 0.085 | 0.600 |
| aime24_25 | Trained LoRA | 0.067 | 0.647 | 0.212 | 0.804 |
| gsm8k | Untrained | 0.044 | 0.878 | 0.024 | 0.784 |
| gsm8k | Temp-Scaled (OOF) | 0.025 | 0.882 | 0.011 | 0.766 |
| gsm8k | Trained LoRA | 0.029 | 0.890 | 0.010 | 0.899 |
| math500 | Untrained | 0.067 | 0.865 | 0.051 | 0.678 |
| math500 | Temp-Scaled (OOF) | 0.039 | 0.869 | 0.051 | 0.674 |
| math500 | Trained LoRA | 0.098 | 0.892 | 0.056 | 0.774 |
| math500_L4_5 | Untrained | 0.069 | 0.843 | 0.051 | 0.687 |
| math500_L4_5 | Temp-Scaled (OOF) | 0.033 | 0.847 | 0.048 | 0.683 |
| math500_L4_5 | Trained LoRA | 0.124 | 0.857 | 0.075 | 0.848 |
| mmlu_pro | Untrained | 0.179 | 0.814 | 0.093 | 0.677 |
| mmlu_pro | Temp-Scaled (OOF) | 0.047 | 0.819 | 0.029 | 0.666 |
| mmlu_pro | Trained LoRA | 0.115 | 0.832 | 0.084 | 0.766 |

## Action Breakdown (k=8, absent_recovery excludes t=0 exits)

| Benchmark | Variant | t=0 Exit | Avg Succeed | Avg Fail | Avg Full | True Absent Recovery |
|---|---|---:|---:|---:|---:|---:|
| aime24_25 | Untrained | 0.0% | 0.73 | 0.32 | 6.95 | 0.0% |
| aime24_25 | Trained LoRA | 0.0% | 0.57 | 0.03 | 7.40 | 0.0% |
| gsm8k | Untrained | 17.5% | 0.91 | 0.00 | 5.69 | 0.0% |
| gsm8k | Trained LoRA | 50.0% | 1.18 | 0.00 | 2.83 | 0.0% |
| math500 | Untrained | 34.0% | 2.38 | 0.01 | 2.89 | 0.0% |
| math500 | Trained LoRA | 41.0% | 2.36 | 0.00 | 2.36 | 0.0% |
| math500_L4_5 | Untrained | 10.0% | 3.15 | 0.03 | 4.03 | 0.0% |
| math500_L4_5 | Trained LoRA | 12.5% | 3.27 | 0.00 | 3.73 | 0.0% |
| mmlu_pro | Untrained | 44.7% | 2.37 | 0.01 | 2.05 | 0.0% |
| mmlu_pro | Trained LoRA | 56.7% | 1.56 | 0.01 | 1.90 | 0.0% |

## Threshold & Mode Sweep (k=8)

| Benchmark | Mode | Untrained Acc (tok) | Trained LoRA Acc (tok) |
|---|---|---:|---:|
| aime24_25 | Paper default (t=0.70, t0=on) | 70.0% (13109) | 70.0% (13706) |
| aime24_25 | High-acc (t=0.90, t0=on) | 70.0% (13215) | 70.0% (13745) |
| aime24_25 | Ultra-acc (t=0.95, t0=on) | 70.0% (13227) | 70.0% (13749) |
| aime24_25 | Pure fusion (no exit, sw=0.2) | 70.0% (13240) | 70.0% (13762) |
| aime24_25 | Pure fusion + MC rho=0.95 | 70.0% (13240) | 70.0% (13762) |
| gsm8k | Paper default (t=0.70, t0=on) | 91.2% (1797) | 90.0% (1103) |
| gsm8k | High-acc (t=0.90, t0=on) | 93.8% (2035) | 93.8% (1388) |
| gsm8k | Ultra-acc (t=0.95, t0=on) | 93.8% (2069) | 93.8% (1573) |
| gsm8k | Pure fusion (no exit, sw=0.2) | 93.8% (2102) | 96.2% (2102) |
| gsm8k | Pure fusion + MC rho=0.95 | 93.8% (2102) | 96.2% (2102) |
| math500 | Paper default (t=0.70, t0=on) | 86.0% (3520) | 85.0% (3444) |
| math500 | High-acc (t=0.90, t0=on) | 92.0% (4540) | 91.0% (3986) |
| math500 | Ultra-acc (t=0.95, t0=on) | 92.0% (4780) | 91.0% (4268) |
| math500 | Pure fusion (no exit, sw=0.2) | 91.0% (5343) | 92.0% (5353) |
| math500 | Pure fusion + MC rho=0.95 | 91.0% (5343) | 92.0% (5353) |
| math500_L4_5 | Paper default (t=0.70, t0=on) | 87.5% (6419) | 85.0% (6609) |
| math500_L4_5 | High-acc (t=0.90, t0=on) | 92.5% (7550) | 92.5% (7448) |
| math500_L4_5 | Ultra-acc (t=0.95, t0=on) | 92.5% (7757) | 90.0% (7596) |
| math500_L4_5 | Pure fusion (no exit, sw=0.2) | 90.0% (8090) | 90.0% (8116) |
| math500_L4_5 | Pure fusion + MC rho=0.95 | 90.0% (8090) | 90.0% (8116) |
| mmlu_pro | Paper default (t=0.70, t0=on) | 83.3% (2504) | 83.3% (2091) |
| mmlu_pro | High-acc (t=0.90, t0=on) | 83.3% (3269) | 86.0% (2816) |
| mmlu_pro | Ultra-acc (t=0.95, t0=on) | 83.3% (3561) | 86.0% (3058) |
| mmlu_pro | Pure fusion (no exit, sw=0.2) | 83.3% (4786) | 85.3% (4770) |
| mmlu_pro | Pure fusion + MC rho=0.95 | 82.7% (4786) | 85.3% (4770) |
