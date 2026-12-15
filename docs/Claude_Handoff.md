# FocusLens project handoff

The active project now trains and serves a binary Low/High head. See the [current README](../README.md) and [Binary Evaluation](Binary_Evaluation.md). The snapshot below records the earlier pipeline.

Snapshot as of **13 December 2026**.

## Workspace and status

- Project folder `C:\College Full\Projects\FocusLens`. Claude already has access to this workspace. All relative paths below start at this folder.
- Git baseline at the time of this handoff `main` at `0bc1a31` (`testing demo`). The tree was clean before this handoff file was added.
- FocusLens is a BINUS Deep Learning final project for **COMP6826001 (2026/2027)**. It classifies the four DAiSEE visual engagement labels from video and presents estimates for temporary face tracks in an uploaded clip or a live front-of-class camera view.
- **Current phase** Phase 5, application and practical validation. The dataset audit and cache, M0–M2 full training, M2 held-out Test evaluation, and M3–M5 follow-up experiments are complete. Physical classroom webcam validation and the final report are still open.
- **Hardware** The local Windows laptop is CPU-only. It was used for data preparation, offline evaluation, and the demo. A teammate’s RTX 3060 ran full M0–M2 training. M3–M5 ran locally on CPU.

Engagement here refers to the model’s estimate of annotated visual behavior. Concentration, comprehension, and gaze direction require separate evidence. Read [README](../README.md) for the current phase checklist and [Project Status](Project_Status.md) for evidence and decision history.

## Dataset and preprocessing

The dataset is stored in `data/raw/DAiSEE/`. It has four engagement labels, `0 Very Low`, `1 Low`, `2 High`, and `3 Very High`. The project preserves DAiSEE’s official participant-separated Train, Validation, and Test splits. The official split CSVs take priority, with `AllLabels.csv` used as a fallback for Train and Validation.

The audit found 9,067 available videos, one Train manifest entry with a missing video, and 82 Test videos without an engagement label. No participant or clip IDs overlapped across splits, and no byte-identical duplicates were found. All available videos passed decoding checks at the beginning, middle, and end.

The offline pipeline samples **16 evenly spaced frame positions** per clip, uses **OpenCV Haar Cascade** to detect faces, and follows the selected face across sampled positions. It adds a **15% margin** to the crop and resizes it to **112 × 112 RGB**. All 16 positions must decode and at least eight positions must have usable crops. Missing face crops are filled with the nearest usable crop in time. The versioned `.npz` cache records sequences and preprocessing outcomes.

| Split | Clips with usable cache |
|---|---:|
| Train | 5,434 |
| Validation | 1,652 |
| Test | 1,733 of 1,784 labeled clips |

The Train cache contains just 34 Very Low and 207 Low clips. The Test cache contains four Very Low clips. Report per-class recall with these support counts.

## Model and experiment results

The main model uses **ImageNet-pretrained MobileNetV3-Small**. It normalizes the RGB inputs with ImageNet statistics, extracts one embedding per frame, averages the embeddings over time, and passes the result through a linear four-class head. B0 is an earlier custom CNN pilot. M0–M2 used the same cache, batch size 4, 10 epochs, and seed 42. Checkpoints were selected by Validation macro-F1.

| Experiment | Configuration | Best Validation macro-F1 |
|---|---|---:|
| M0 | Frozen backbone, train the classifier | 0.2687 |
| M1 | Fine-tune the last two feature blocks and classifier | 0.2849 |
| **M2** | M1 with class-weighted cross-entropy | **0.2993** |
| M3 | Train-only oversampling with inverse-square-root class frequency | 0.3002 |
| M4 | GRU aggregation | 0.2778 |
| M5 | Add eye and head landmark features | 0.3039 |

**M2 epoch 9 is the demo checkpoint.** M3 failed to detect Very Low on Validation and cut High recall beyond the allowed threshold. M5 recovered one Very Low example and improved macro-F1 but failed the Low and High recall checks. M4 reduced macro-F1. The comparisons use one seed. See [M2 error analysis and follow-up experiments](Analisis_Kesalahan_M2.md).

On held-out Test, M2 scored **0.2394 macro-F1 and 46.22% accuracy**, with recall of **0/4 Very Low**, **2/76 Low**, **597/863 High**, and **202/790 Very High**. An always-High baseline scored **0.1662 macro-F1 and 49.80% accuracy** on the same clips. M2 improved macro-F1 over this baseline while still favoring High and missing most lower-engagement examples.

## Demo pipeline

Streamlit supports classroom video uploads, single-person video uploads, and a live multi-face camera through WebRTC. The app uses **BlazeFace** and a position-based tracker with temporary IDs. Live mode uses **MediaPipe Face Landmarker** to show head orientation relative to each track’s calibrated forward pose. Head orientation and the M2 engagement estimate are displayed separately.

A CPU worker processes the latest available frame while the preview runs. M2’s first estimate needs around **10 seconds**. Every new sampled frame then replaces the oldest of the 16 samples, targeting an engagement update about every **0.67 seconds**. A missing face temporarily hides its label. The app was exercised with a simulated browser camera and a 1080p classroom replay. The held-out DAiSEE metrics are from the **offline Haar pipeline**. The **BlazeFace demo** still needs validation on a physical classroom webcam.

## File map

| Path | Contents |
|---|---|
| `README.md` | Pipeline, phase checklist, and setup and run commands |
| `docs/Project_Status.md` | Audit, training, Test results, and demo verification |
| `docs/Analisis_Kesalahan_M2.md` | Error analysis and M3–M5 results |
| `docs/GPU_Handoff.md` | Webcam test plan, GPU reproduction, and candidate comparison |
| `docs/AI_Usage_Log.md` | AI assistance and verification record |
| `notebooks/focuslens_eda.ipynb` | Dataset exploration |
| `app.py` | Streamlit entry point |
| `scripts/audit_dataset.py`, `scripts/audit_video_decode.py`, `scripts/check_video_duplicates.py` | Dataset and split checks |
| `scripts/smoke_preprocess.py`, `scripts/build_frame_cache.py`, `scripts/audit_frame_cache.py` | Sampling, crops, cache generation, and cache verification |
| `scripts/train_b0.py`, `scripts/train_mobilenet.py`, `scripts/evaluate_mobilenet.py`, `scripts/check_validation_candidate.py` | Training, evaluation, and candidate acceptance checks |
| `scripts/classroom_camera.py`, `scripts/classroom_inference.py`, `scripts/classroom_detectors.py`, `scripts/classroom_head_pose.py`, `scripts/demo_inference.py` | Live worker, tracking, detection, head orientation, and model inference |
| `tests/` | Automated dataset, model, and camera regression tests |
| `data/raw/DAiSEE/DataSet/`, `data/raw/DAiSEE/Labels/` | Local videos and annotations |
| `data/processed/audit/` | Manifest and audit outputs |
| `data/processed/frame_cache/f40f993aef2e6c1d/` | Main processed DAiSEE cache |
| `data/processed/runs/mobilenet-full-20261206/M2-full/` | Selected `best.pt` and reference `history.json` |
| `data/processed/evaluation/m2-epoch9-test.json` | Full Test metrics and confusion matrix |
| `data/processed/evaluation/classroom-demo-verification.json` | Browser demo verification |
| `data/processed/models/` | Local `blaze_face_full_range.tflite` and `face_landmarker.task` assets |
| `focuslens-venv/` | Local Windows Python environment |

The `data/` and `focuslens-venv/` directories are ignored by Git. Read the dataset and artifacts directly from the shared workspace as needed. See the [demo launch instructions](../README.md#menjalankan-demo-lokal) to run the current app.

## Remaining work

1. **Validate the physical webcam.** Test several volunteers at different distances and record face coverage, ID breaks and swaps, estimate coverage, and preview latency. Compare tracking changes using the same replay clip.
2. **If improving the classifier**, consider a controlled M2 experiment with mild Train-only crop augmentation applied consistently within each clip. Use the existing Validation protocol and compare macro-F1 and each class’s recall against M2. This experiment is proposed.
3. **Finish the report.** Document learning curves, robustness and usability findings, limitations, and reproduction steps. Report classroom demo observations separately from the measured DAiSEE Test results.
