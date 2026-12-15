# Model evaluation results

For the active two-output model and its held-out Test evaluation, see [Binary Evaluation](Binary_Evaluation.md). This page records encoder development and earlier comparisons.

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

This post-argmax mapping was used by the earlier demo and is a comparison baseline for the direct binary head. These metrics are from cached DAiSEE clips.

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

## Binary heads on the frozen M2 encoder

The 14 December 2026 experiment grouped Very Low and Low into the lower-engagement class and High and Very High into the higher-engagement class. The M2 epoch 9 encoder stayed frozen. Two new linear heads were trained on the same mean-pooled embeddings, standardized using the Train split. Both started at zero and used full-batch L-BFGS with the same L2 penalty (0.01). The only difference was the training loss weight for lower engagement. The higher-to-lower weight ratio was 1:1 or 1:2. Evaluation used the default argmax for every head.

Train contained 241 lower-engagement and 5,193 higher-engagement clips. Validation contained 176 and 1,476, respectively. A candidate had to exceed merged M2 on binary macro-F1 and lower-engagement recall while at least matching lower-engagement precision. The majority-class baseline predicts higher engagement for all clips.

| Model | Binary macro-F1 | Accuracy | Lower recall | Lower precision | False positives / false negatives for lower engagement |
|---|---:|---:|---:|---:|---:|
| Always higher | 0.4719 | 89.35% | 0/176 (0%) | — | 0 / 176 |
| M2 with predictions merged | **0.5503** | 86.32% | 24/176 (13.64%) | 24/98 (24.49%) | 74 / 152 |
| Binary head 1:1 | 0.5389 | 86.44% | 20/176 (11.36%) | 20/88 (22.73%) | 68 / 156 |
| Binary head 1:2 | 0.5428 | 83.29% | **30/176 (17.05%)** | 30/160 (18.75%) | 130 / 146 |

Compared with the 1:1 head, 1:2 caught 10 additional lower-engagement clips and added 62 false positives. Compared with merged M2, it caught six additional lower-engagement clips and added 56 false positives. Its lower-engagement F1 was 0.1786, compared with 0.1752 for merged M2. Both heads failed the original acceptance criteria against merged M2. The 1:2 head was later selected for the direct binary project because it had the higher Validation macro-F1 among the two trained heads. [Binary Evaluation](Binary_Evaluation.md)

The run took 504.83 seconds with four CPU threads. The report with confusion matrices and both trained heads is in `data/processed/runs/m2-binary-heads-20261214/`. The report records the source M2 checkpoint hash.

Reproduce locally using a new output directory if this run already exists.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& .\focuslens-venv\Scripts\python.exe -m scripts.train_binary_heads --cache data/processed/frame_cache/f40f993aef2e6c1d --output data/processed/runs/m2-binary-heads-20261214
```

## Participant-grouped binary model comparison

This comparison uses a MobileNetV3-Small encoder with frozen ImageNet weights. Its weights have seen no DAiSEE participants. Candidate inputs are the mean of 16 frame embeddings, optionally with their temporal standard deviations and mean absolute differences between consecutive frames. The four-class M2 model retains its original role as the demo checkpoint and supplies the merged binary Validation benchmark.

Four stratified, participant-grouped outer folds on Train compare 14 configurations spanning regularized logistic regression, SVM, nearest neighbors, Extra Trees, gradient boosting, and a small MLP. For each outer fold, a disjoint set of participants inside its training partition calibrates the threshold by macro-F1. Scaling and PCA, where applicable, are fitted with the classifier on the fit partition. Candidate ranking uses mean outer-fold average precision for lower engagement, with macro-F1 as the tiebreaker. This ranking measures class separation across thresholds and gives each held-out fold equal weight.

The selected configuration is refitted on all Train clips. Its final threshold is chosen from out-of-fold Train scores before evaluating it on the official Validation split. The Validation gate compares binary macro-F1, lower-engagement recall, and lower-engagement precision against merged M2. Fit versus held-out scores, fold variability, and a half-versus-full participant learning curve diagnose generalization and capacity without assuming the scores prove the absence of either overfitting or underfitting.

| Configuration | Fit AP | Held-out AP ± SD | Held-out macro-F1 |
|---|---:|---:|---:|
| Logistic C=0.01 | 0.3856 | 0.0543 ± 0.0067 | 0.4868 |
| Logistic C=0.1 | 0.5987 | 0.0691 ± 0.0096 | 0.5116 |
| **Logistic C=1** | **0.8531** | **0.0737 ± 0.0165** | **0.5135** |
| Logistic C=0.01, lower weight ×2 | 0.4191 | 0.0559 ± 0.0080 | 0.4987 |
| Logistic C=0.01, balanced weights | 0.3823 | 0.0573 ± 0.0112 | 0.5158 |
| Logistic with temporal features, C=0.01 | 0.8737 | 0.0603 ± 0.0116 | 0.5143 |
| Logistic with temporal features, C=0.1 | 0.9999 | 0.0575 ± 0.0101 | 0.5102 |
| Linear SVM | 0.6064 | 0.0659 ± 0.0104 | 0.5164 |
| RBF SVM | 0.8427 | 0.0473 ± 0.0076 | 0.4665 |
| RBF SVM, lower weight ×2 | 0.6082 | 0.0454 ± 0.0055 | 0.4725 |
| Nearest neighbors | 1.0000 | 0.0535 ± 0.0088 | 0.4975 |
| Extra Trees | 0.9341 | 0.0477 ± 0.0073 | 0.4880 |
| Gradient boosting | 0.9202 | 0.0588 ± 0.0073 | 0.5051 |
| MLP | 0.9805 | 0.0443 ± 0.0090 | 0.4791 |

AP refers to average precision for lower engagement. The mean held-out positive prevalence across folds was about 4.44%, which is the AP of a constant scorer. The selected logistic model ranked highest by held-out AP. Linear SVM had the highest mean held-out macro-F1, 0.5164, at thresholds calibrated inside each fold. The large gaps for temporal logistic, trees, and MLP indicate that fit performance transferred poorly across participants. Nearest neighbors scores its own training examples with distance weighting, so its fit AP of 1.0000 reflects self-matching. The MLP also reached its iteration cap in at least one fold. Its result applies to the tested training budget.

For selected logistic C=1, increasing the fit set from about 27 to 53 participants per fold raised mean held-out AP from **0.0550 to 0.0703** while mean fit AP fell from 0.9267 to 0.7186. Stronger regularization lowered fit AP and also lowered held-out AP on the tested grid. These checks show a persistent generalization gap and give little support to underfitting as the main explanation for the selected head. The results concern these frozen ImageNet features and settings.

| Official Validation, 176 lower and 1,476 higher clips | Binary macro-F1 | Lower recall | Lower precision | Lower false positives / false negatives |
|---|---:|---:|---:|---:|
| M2 predictions merged | **0.5503** | **24/176 (13.64%)** | 24/98 (24.49%) | 74 / 152 |
| Selected logistic C=1 | 0.5359 | 15/176 (8.52%) | **15/47 (31.91%)** | 32 / 161 |

The selected candidate reduced false positives by 42 and detected nine fewer lower-engagement clips than merged M2. It failed the macro-F1 and recall checks. The demo keeps the M2 checkpoint, and the experiment stopped at Validation. The shared embedding cache took 376.2 seconds to build and the model comparison took 28.93 seconds on CPU. The local `data/processed/runs/binary-methods-20261214/comparison.json` contains fold metrics and supports, convergence warnings, thresholds, the learning curve, and the final decision.

Reproduce with the project’s Python environment, including scikit-learn and joblib. Choose a new run directory when reproducing an existing result.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '2'
$run = 'data/processed/runs/binary-methods-20261214'
& .\focuslens-venv\Scripts\python.exe -m scripts.build_binary_features --cache data/processed/frame_cache/f40f993aef2e6c1d --output "$run/imagenet-features.npz"
& .\focuslens-venv\Scripts\python.exe -m scripts.compare_binary_methods --features "$run/imagenet-features.npz" --reference data/processed/runs/m2-binary-heads-20261214/validation.json --output "$run/comparison.json"
```

## Four-class loss-weight comparison

This CPU experiment preserves all four DAiSEE labels. Every run starts from the same ImageNet MobileNetV3-Small weights and classifier initialization, fine-tunes the last two feature blocks and classifier, and sees the same shuffled batches. The learning rates are 0.0001 for the feature blocks and 0.001 for the classifier. The experiment caches the float32 activations of the frozen prefix so the trainable blocks can be fine-tuned without repeating the frozen computation. The original M2 used batch size 4 on GPU. This comparison uses batch size 16 on CPU, so inverse-frequency weighting is rerun in the same setup as the controls.

Weights are relative to High and ordered Very Low, Low, High, Very High. The scenarios are uniform, moderate (`4:2:1:1`), inverse square root of class frequency, inverse effective sample count (`beta=0.999`), and inverse class frequency. Weights are computed from Train where applicable. Checkpoints are selected by four-class Validation macro-F1. The acceptance check against the deployed M2 also requires at least one correct Very Low prediction, preserves Low recall and precision, and limits the loss of High or Very High recall to five percentage points each.

| Model or weight scheme | Weights | Best epoch | Macro-F1 | Accuracy | Correct Very Low / Low / High / Very High | Low precision | Low false positives |
|---|---|---:|---:|---:|---|---:|---:|
| Original M2, GPU batch size 4 | 77.21 / 12.68 / 1 / 1.02 | 9 | 0.2993 | **50.06%** | 0 / 22 / 557 / 248 | 22.45% | 76 |
| Uniform | 1 / 1 / 1 / 1 | 8 | 0.2889 | 48.31% | 0 / 15 / 370 / 413 | 21.13% | 56 |
| Moderate | 4 / 2 / 1 / 1 | 10 | **0.3022** | 49.52% | 0 / 19 / 443 / 356 | 26.03% | 54 |
| Square-root inverse frequency | 8.79 / 3.56 / 1 / 1.01 | 7 | 0.2977 | 49.52% | 0 / 15 / 465 / 338 | **26.79%** | 41 |
| Inverse effective sample count | 27.74 / 4.96 / 1 / 1.00 | 9 | 0.2922 | 47.94% | 0 / 19 / 390 / 383 | 17.92% | 87 |
| Inverse frequency, CPU batch size 16 | 77.21 / 12.68 / 1 / 1.02 | 9 | 0.2929 | 45.46% | 0 / 35 / 362 / 354 | 15.77% | 187 |

Support was 19 / 157 / 891 / 585. Moderate weighting beat the same-setup uniform baseline by 0.0133 macro-F1 and recovered four additional Low clips with two fewer Low false positives. Compared with deployed M2, its Low recall fell from 14.01% to 12.10% and High recall from 62.51% to 49.72%. Its 0.0030 macro-F1 improvement therefore came with material class-level trade-offs. The stronger inverse-frequency weights recovered 35 Low clips but produced 187 Low false positives. The square-root run made 29 Very Low predictions at its best epoch, all false positives. **No run recognized any of the 19 Very Low clips at any of the 50 epochs.**

The moderate run's online Train macro-F1 reached 0.5057 at its selected epoch, with 0.3022 on Validation. This gap is consistent with limited generalization, and the comparison uses one seed. All five runs failed the acceptance check, so the existing four-class M2 remains deployed. No candidate was evaluated on Test. The CPU run took 53 minutes 20 seconds, including about 3 minutes 45 seconds to cache the frozen prefix. The full histories, confusion matrices, and saved checkpoints are in `data/processed/runs/multiclass-weights-20261214/`.

Reproduce with a new output directory for each run.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& .\focuslens-venv\Scripts\python.exe -m scripts.compare_multiclass_weights --cache data/processed/frame_cache/f40f993aef2e6c1d --reference data/processed/runs/mobilenet-full-20261206/M2-full/history.json --output data/processed/runs/multiclass-weights-20261214
```
