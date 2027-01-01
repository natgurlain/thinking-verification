# Qwen4-35B-A3B v3 Thinking-Mode Diagnostic (NVIDIA RTX PRO 6000 Blackwell Server Edition, thinking=True, k=8)

## 1. Headroom & Ceiling

| Benchmark | n | CoT@1 | MV@k (tok) | CW-SC@k | Oracle pass@k | pass@k - MV@k | Mixed % |
|---|---:|---:|---:|---:|---:|---:|---:|
| aime24_25 | 60 | 71.7% | 86.7% (27771) | 86.7% | 90.0% | +3.3 pp | 48.3% |
| bigcodebench | 80 | 48.8% | 53.8% (12060) | 53.8% | 63.7% | +10.0 pp | 42.5% |
| gpqa_diamond | 198 | 83.3% | 86.4% (20533) | 85.9% | 93.4% | +7.1 pp | 23.7% |

## 2. Pooled vs. *Within-Question* Path AUROC (Mixed-Outcome Questions Only)

| Benchmark | n_mixed | Scorer | Pooled AUROC | Within-Q AUROC | Path ECE |
|---|---:|---|---:|---:|---:|
| aime24_25 | 29 | Logprob-Tail Probe (9 feat) | 0.856 | **0.606** | 0.242 |
| aime24_25 | 29 | CW-SC P(Yes) | 0.897 | **0.712** | 0.163 |
| aime24_25 | 29 | Untrained PGR Path | 0.892 | **0.736** | 0.163 |
| aime24_25 | 29 | Zero-Flush Frozen Probe (1638K) | 0.874 | **0.708** | 0.146 |
| aime24_25 | 29 | Low-Rank r=8 LoRA (+val Platt) | 0.925 | **0.805** | 0.129 |
| bigcodebench | 34 | Logprob-Tail Probe (9 feat) | 0.577 | **0.620** | 0.181 |
| bigcodebench | 34 | CW-SC P(Yes) | 0.578 | **0.549** | 0.472 |
| bigcodebench | 34 | Untrained PGR Path | 0.559 | **0.545** | 0.438 |
| bigcodebench | 34 | Zero-Flush Frozen Probe (1638K) | 0.627 | **0.611** | 0.048 |
| bigcodebench | 34 | Low-Rank r=8 LoRA (+val Platt) | 0.629 | **0.608** | 0.132 |
| gpqa_diamond | 47 | Logprob-Tail Probe (9 feat) | 0.803 | **0.575** | 0.220 |
| gpqa_diamond | 47 | CW-SC P(Yes) | 0.777 | **0.539** | 0.101 |
| gpqa_diamond | 47 | Untrained PGR Path | 0.756 | **0.519** | 0.093 |
| gpqa_diamond | 47 | Zero-Flush Frozen Probe (1638K) | 0.767 | **0.543** | 0.129 |
| gpqa_diamond | 47 | Low-Rank r=8 LoRA (+val Platt) | 0.835 | **0.609** | 0.061 |

## 3. Selection / Fusion Accuracy (Paired Bootstrap 95% CI vs MV@k)

| Benchmark | Method | Acc | Δ vs MV | 95% CI | McNemar p |
|---|---|---:|---:|---:|---:|
| aime24_25 | CW-SC Linear | 86.7% | +0.0 pp | [+0.0, +0.0] | 1.000 |
| aime24_25 | Frozen Probe (Softmax Log-Odds) | 85.0% | -1.7 pp | [-5.0, +0.0] | 1.000 |
| aime24_25 | LoRA Linear (p_path) | 86.7% | +0.0 pp | [+0.0, +0.0] | 1.000 |
| aime24_25 | LoRA Softmax Log-Odds | 85.0% | -1.7 pp | [-5.0, +0.0] | 1.000 |
| aime24_25 | LoRA + Val Platt | 86.7% | +0.0 pp | [+0.0, +0.0] | 1.000 |
| bigcodebench | CW-SC Linear | 53.8% | +0.0 pp | [-6.2, +6.2] | 1.000 |
| bigcodebench | Frozen Probe (Softmax Log-Odds) | 55.0% | +1.2 pp | [-3.8, +6.2] | 1.000 |
| bigcodebench | LoRA Linear (p_path) | 52.5% | -1.2 pp | [-8.8, +6.2] | 1.000 |
| bigcodebench | LoRA Softmax Log-Odds | 52.5% | -1.2 pp | [-8.8, +6.2] | 1.000 |
| bigcodebench | LoRA + Val Platt | 52.5% | -1.2 pp | [-8.8, +6.2] | 1.000 |
| bigcodebench | Behavioral Cluster (Self-Tests) | 51.2% | -2.5 pp | [-6.2, +0.0] | 0.500 |
| gpqa_diamond | CW-SC Linear | 85.9% | -0.5 pp | [-1.5, +0.0] | 1.000 |
| gpqa_diamond | Frozen Probe (Softmax Log-Odds) | 85.9% | -0.5 pp | [-1.5, +0.0] | 1.000 |
| gpqa_diamond | LoRA Linear (p_path) | 86.4% | +0.0 pp | [-1.5, +1.5] | 1.000 |
| gpqa_diamond | LoRA Softmax Log-Odds | 86.9% | +0.5 pp | [-1.0, +2.5] | 1.000 |
| gpqa_diamond | LoRA + Val Platt | 86.4% | +0.0 pp | [-1.5, +1.5] | 1.000 |

## 4. Automated Pre-Registered Verdict
- **aime24_25**: headroom=+3.3 pp | within-q CW=0.712 / Probe=0.708 / LoRA=0.805 → **GO: Genuine within-question discriminator (>=0.68 & +0.05 over CW-SC)**
- **bigcodebench**: headroom=+10.0 pp | within-q CW=0.549 / Probe=0.611 / LoRA=0.608 → **DROP FULL-PREFIX LORA: zero-flush probe matches within 0.02**
- **gpqa_diamond**: headroom=+7.1 pp | within-q CW=0.539 / Probe=0.543 / LoRA=0.609 → **MIXED / COLLECT MORE DATA**
