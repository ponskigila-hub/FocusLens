# Model evaluation results

Built on 13 December 2026 from `history.json` in each run under `data/processed/runs/` and from `data/processed/evaluation/m2-epoch9-test.json`. Each row uses the Validation-best epoch. All runs: same cache, batch size 4, 10 epochs, seed 42, one seed only.

## Validation (1,652 clips; class support 19 / 157 / 891 / 585)

| Model | Configuration | Trained on | Best epoch | Macro-F1 | Accuracy | Recall Very Low / Low / High / Very High | Train+val time (min) |
|---|---|---|---:|---:|---:|---|---:|
| Always-High | Predicts the Train majority class | — | — | 0.1752 | 53.93% | 0/19 / 0/157 / 891/891 / 0/585 | — |
| B0 | Custom CNN, **pilot only** (32-clip balanced subset, 1 epoch) | GPU | 1 | not comparable | not comparable | not comparable | — |
| M0 | MobileNetV3-Small, frozen backbone | GPU | 9 | 0.2687 | 50.91% | 0/19 / 0/157 / 447/891 / 394/585 | 10.5 |
| M1 | M0 + fine-tune last 2 blocks | GPU | 8 | 0.2849 | 48.79% | 0/19 / 12/157 / 452/891 / 342/585 | 9.4 |
| **M2** | M1 + class-weighted CE (**selected**) | GPU | 9 | 0.2993 | 50.06% | 0/19 / 22/157 / 557/891 / 248/585 | 14.2 |
| M3 | M1 + Train-only oversampling | CPU | 2 | 0.3002 | 48.18% | 0/19 / 27/157 / 477/891 / 292/585 | 28.6 |
| M4 | M2 with GRU instead of mean pooling | CPU | 6 | 0.2778 | 47.22% | 0/19 / 13/157 / 449/891 / 318/585 | 55.2 |
| M5 | M2 + eye/head landmark features | CPU | 6 | 0.3039 | 47.52% | 1/19 / 21/157 / 465/891 / 298/585 | 25.2 |

## Test (1,733 clips; class support 4 / 76 / 863 / 790). Opened once, M2 only.

| Model | Macro-F1 | Accuracy | Recall Very Low / Low / High / Very High |
|---|---:|---:|---|
| Always-High | 0.1662 | 49.80% | 0/4 / 0/76 / 863/863 / 0/790 |
| **M2 epoch 9** | 0.2394 | 46.22% | 0/4 / 2/76 / 597/863 / 202/790 |
| M0, M1, M3, M4, M5 | not evaluated (by design) | | |

## Reading notes

- Validation was used both to pick the epoch and to compare models, so Validation scores are optimistic. Only the M2 Test row is an unbiased estimate.
- M2, M3 and M5 differ by ≤0.0046 macro-F1 on one seed. That is not enough to rank them.
- M3–M5 ran on CPU and M0–M2 on GPU, so device effects are not isolated. Times are not comparable across devices.
- M2 beats always-High on macro-F1 but not on accuracy, on both splits.
- M2 deployment cost (CPU, 12-clip benchmark): inference median 17.25 ms per clip, checkpoint 6.68 MB. Other models: [RESULT REQUIRED].
- Sources for the reasons M3–M5 were rejected: `docs/Analisis_Kesalahan_M2.md`.

## Merged-label re-scoring (no retraining)

From `scripts/rescore_merged_labels.py` → `data/processed/evaluation/merged-label-rescoring.json`. The 4-class predictions are mapped after argmax: 3-class merges Very Low + Low; binary is low (Very Low + Low) vs engaged (High + Very High). The models were still trained on 4 classes.

| Split | Model | 4-class macro-F1 | 3-class macro-F1 | Binary macro-F1 | Low recall | Low precision |
|---|---|---:|---:|---:|---:|---:|
| Validation | Always-High | 0.1752 | 0.2336 | 0.4719 | 0/176 | — |
| Validation | M0 | 0.2687 | 0.3583 | 0.4719 | 0/176 | — |
| Validation | M1 | 0.2849 | 0.3771 | 0.5125 | 12/176 | 12/70 |
| Validation | **M2** | 0.2993 | 0.3999 | 0.5503 | 24/176 | 24/98 |
| Validation | M3 | 0.3002 | 0.3994 | 0.5349 | 30/176 | 30/178 |
| Validation | M4 | 0.2778 | 0.3697 | 0.5031 | 14/176 | 14/119 |
| Validation | M5 | 0.3039 | 0.4011 | 0.5412 | 32/176 | 32/178 |
| Test | Always-High | 0.1662 | 0.2216 | 0.4882 | 0/80 | — |
| Test | **M2** | 0.2394 | 0.3132 | 0.4746 | 2/80 | 2/146 |

On Test, M2 is below always-High on binary macro-F1: it does not yet separate low engagement from engaged for new participants.

## Robustness of M2 on the same Validation clips

From `scripts/check_robustness.py` → `data/processed/evaluation/m2-validation-robustness.json` (CPU, 1,652 Validation clips). Each condition is applied to all 16 frames of every clip. Test was not used.

| Condition | Macro-F1 | Accuracy | Recall VL / L / H / VH | Predictions changed vs clean |
|---|---:|---:|---|---:|
| Clean | 0.2990 | 50.00% | 0/19 · 22/157 · 556/891 · 248/585 | 0 |
| Brightness ×0.6 | 0.3002 | 49.76% | 0/19 · 23/157 · 544/891 · 255/585 | 180 |
| Brightness ×0.8 | 0.3021 | 50.06% | 0/19 · 23/157 · 548/891 · 256/585 | 80 |
| Brightness ×1.2 | 0.2894 | 48.91% | 0/19 · 23/157 · 575/891 · 210/585 | 92 |
| Brightness ×1.4 | 0.2914 | 48.85% | 0/19 · 24/157 · 569/891 · 214/585 | 148 |
| Blur σ=1 | 0.2885 | 51.76% | 0/19 · 26/157 · 682/891 · 147/585 | 368 |
| Blur σ=2 | 0.2554 | 50.42% | 0/19 · 27/157 · 731/891 · 75/585 | 654 |
| Downscale to 56 px | 0.2794 | 48.61% | 0/19 · 39/157 · 639/891 · 125/585 | 509 |
| Downscale to 28 px | 0.2673 | 52.91% | 0/19 · 17/157 · 750/891 · 107/585 | 559 |

- Brightness changes move macro-F1 by at most 0.010 within ×0.6–1.4.
- Blur and low resolution change up to 40% of predictions and push them toward High: Very High recall falls from 248/585 to 75/585 at σ=2. Accuracy rises only because High is the largest class.
- Implication for classroom mode: small or blurry faces are likely to be biased toward "High". This is a measured effect of simulated degradation, not a classroom measurement.
- Clean macro-F1 here is 0.2990 vs 0.2993 in `history.json`. The CPU re-prediction differs from the GPU log by one clip (High predicted as High on CPU, Very High on GPU), the same one-clip difference noted in `Analisis_Kesalahan_M2.md`. It is floating-point variation between devices, not a different model.

## Low-engagement threshold (negative result)

From `scripts/tune_low_threshold.py` → `data/processed/evaluation/m2-low-threshold-val.json`. A clip is called low when P(Very Low)+P(Low) ≥ t; t was chosen on Validation to maximize low-class F1.

| Validation | Threshold | 4-class macro-F1 | Binary macro-F1 | Low recall | Low precision | Low F1 |
|---|---:|---:|---:|---:|---:|---:|
| Argmax | — | 0.2990 | 0.5503 | 24/176 | 24/98 | 0.175 |
| Tuned | 0.07 | 0.2527 | 0.4820 | 114/176 | 114/736 | 0.250 |

The tuned threshold raises low recall but flags 736 of 1,652 clips (45%) as low, with 15% precision, and lowers both macro-F1 scores. The selected value sits near the bottom of the searched range (0.05–0.95), so the low-class probabilities carry little separable signal. **Not adopted, and not applied to Test.** M2's Test result remains a single evaluation.

## M6 (M2 + Train-only augmentation) vs M2 over three seeds

Run on the RTX 3060 on 13 December 2026 following `docs/GPU_Handoff_M6.md` (PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, 56.1 min for the five new runs). M2 seed 42 is the original reference run. Recomputed from each `history.json`. Validation only; Test was not run.

| Run | Best epoch | Macro-F1 | Accuracy | Recall VL / L / H / VH | Low (VL+L) recall | Low precision | Train−Val macro-F1 at epoch 10 |
|---|---:|---:|---:|---|---:|---:|---:|
| M2 seed 42 | 9 | 0.2993 | 50.06% | 0 · 22 · 557 · 248 | 24/176 | 24/98 | 0.160 |
| M2 seed 43 | 6 | 0.2925 | 45.82% | 0 · 34 · 410 · 313 | 38/176 | 38/297 | 0.206 |
| M2 seed 44 | 9 | 0.2930 | 49.21% | 0 · 20 · 519 · 274 | 21/176 | 21/170 | 0.182 |
| M6 seed 42 | 9 | 0.2974 | 52.42% | 0 · 15 · 607 · 244 | 16/176 | 16/138 | 0.129 |
| M6 seed 43 | 9 | 0.2875 | 48.85% | 0 · 19 · 530 · 258 | 19/176 | 19/156 | 0.152 |
| M6 seed 44 | 4 | 0.3049 | 49.33% | 0 · 23 · 450 · 342 | 24/176 | 24/111 | 0.140 |

| Summary (mean ± SD, 3 seeds) | M2 | M6 |
|---|---:|---:|
| Validation macro-F1 | 0.2949 ± 0.0038 | 0.2966 ± 0.0087 |
| Validation accuracy | 48.37% ± 2.24 | 50.20% ± 1.94 |
| Low recall (pooled) | 83/528 (15.7%) | 59/528 (11.2%) |
| Low precision (pooled) | 83/565 (14.7%) | 59/405 (14.6%) |
| Train−Val macro-F1 gap, epoch 10 | 0.183 ± 0.023 | 0.140 ± 0.012 |

- Paired difference M6 − M2 per seed: −0.0019, −0.0050, +0.0119 (mean +0.0017, SD 0.0090). The difference is smaller than the seed-to-seed spread. The acceptance gate (`check_validation_candidate.py`) failed for all three seeds.
- Augmentation narrowed the Train–Validation gap (train macro-F1 at epoch 10 ≈0.42 vs ≈0.46) without raising Validation macro-F1, and lowered low-engagement recall. Reducing overfitting alone does not fix the weak low-class signal.
- Very Low recall is 0/19 in all six runs.
- **Decision: keep M2 seed 42 as the demo checkpoint. M6 is not adopted.**
- M2's own Validation macro-F1 ranges 0.2925–0.2993 across seeds, and seed 42 is the highest. The single-seed differences reported for M3 (+0.0009) and M5 (+0.0046) fall inside this range, which confirms they cannot be ranked against M2.
