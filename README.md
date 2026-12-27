# FocusLens

FocusLens adalah proyek akhir Deep Learning COMP6826001 BINUS. Sistem ini memantau wajah mahasiswa lewat webcam dan menampilkan estimasi status **Fokus**, **Bosan**, atau **Terdistraksi** untuk dosen pada kuliah online atau presentasi.

Model dilatih pada [DAiSEE](https://arxiv.org/abs/1609.01885). Kelas dibentuk dari label afek DAiSEE dengan aturan berikut:

| Kelas | Aturan |
|---|---|
| Terdistraksi | Engagement ≤ 1 |
| Bosan | Engagement ≥ 2 dan Boredom ≥ 2 |
| Fokus | sisanya |

Label hanya menggambarkan pola visual dalam klip 10 detik. Label ini bukan penilaian konsentrasi atau kemampuan mahasiswa.

## Hasil

Diuji pada 1.784 klip dari 21 orang yang tidak pernah dilihat model.

| Model | Macro-F1 Validation | Macro-F1 Test | Accuracy Test | AUROC Test | CPU per klip |
|---|---:|---:|---:|---:|---:|
| Selalu menebak Fokus | 0,248 | 0,290 | **0,768** | 0,500 | – |
| B0: CNN dari nol | 0,338 | 0,312 | 0,739 | 0,594 | 50 ms |
| E1: MobileNetV3 pretrained | 0,379 | 0,333 | 0,703 | 0,552 | 15 ms |
| E2: E1 + GRU | 0,381 | 0,353 | 0,633 | 0,542 | 16 ms |
| E3: E2 + class weight + augmentasi | 0,422 | 0,372 | 0,605 | 0,547 | 17 ms |
| E5: E3 tanpa GRU, regularisasi kuat | 0,418 | 0,391 | 0,691 | 0,594 | 16 ms |
| **E6: CNN beku + perilaku wajah** | **0,495** | **0,452** | 0,697 | **0,686** | 16 ms + 10 ms/frame landmark |

E6 rata-rata tiga seed: 0,480 Validation dan 0,440 Test. E6 mengenali 26% klip Bosan dan 25% klip Terdistraksi, jadi hasilnya cocok sebagai sinyal kasar, **bukan dasar untuk menilai mahasiswa**.

Repo ini hanya berisi source code. Dataset, checkpoint, dan hasil run tidak disertakan.

## Setup

Python 3.11. Jalankan dari root proyek.

```powershell
py -3.11 -m venv focuslens-venv
.\focuslens-venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\focuslens-venv\Scripts\python.exe -m pip install -r requirements.txt
.\focuslens-venv\Scripts\python.exe -m pip install -e .
```

Untuk GPU, ganti index URL PyTorch dengan build CUDA. Contoh: `https://download.pytorch.org/whl/cu128`.

## Data

Letakkan DAiSEE di `data/raw/DAiSEE/`, dengan subfolder `DataSet/` dan `Labels/`. Folder `data/`, `models/`, `runs/`, dan `reports/` diabaikan Git.

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
& $python -m focuslens.manifest
& $python -m pytest
```

`focuslens.manifest` menulis `data/processed/manifest.csv` dan ringkasannya di `manifest.json`.

## Preprocessing

Unduh detektor wajah BlazeFace dan Face Landmarker dari MediaPipe. Aplikasi membutuhkan keduanya:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite -o models/blaze_face_short_range.tflite
curl.exe -fL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task -o models/face_landmarker.task
```

Lalu bangun cache wajah. Jalankan semua split dalam satu perintah, karena `report.csv` ditulis ulang setiap kali perintah dijalankan.

```powershell
& $python -m focuslens.preprocess --limit 4          # pilot: 4 klip per kelas per split
& $python -m focuslens.preprocess                    # penuh; klip yang sudah ada dilewati
```

Hasilnya:
- `data/processed/cache/<split>/<clip>.npz`, berisi 16 crop 112×112, mask frame terdeteksi, dan statistik kualitas;
- `cache/report.csv`, berisi status dan statistik per klip.

## EDA

```powershell
& $python -m focuslens.eda
```

Perintah ini menulis figur ke `reports/figures/` dan ringkasan ke `reports/eda_summary.json`.

## Training

B0–E5 sebaiknya dilatih di GPU:

```powershell
& $python -m focuslens.train --exp E3 --out runs/E3       # satu eksperimen
& $python -m focuslens.sweep --smoke                      # uji cepat paket multi-seed
& $python -m focuslens.sweep                              # 20 run, bisa dihentikan dan dilanjutkan
```

Hasilnya berupa folder `runs/<EXP>/` berisi `best.pt`, `history.json`, `config.json`, dan `summary.json`.

E6 cukup dilatih di CPU:

```powershell
& $python -m focuslens.landmarks                          # fitur perilaku, sekitar 30 menit
& $python -m focuslens.overfit features                   # embedding CNN beku, sekitar 3 menit
& $python -m focuslens.fusion cv                          # CV per orang, opsional
& $python -m focuslens.fusion train --pool mlp --hidden 16
```

## Evaluasi dan perbandingan

```powershell
& $python -m focuslens.evaluate --run runs/E6 --split Validation
& $python -m focuslens.landmarks --perturb Test           # hanya untuk robustness E6
& $python -m focuslens.evaluate --run runs/E6 --split Test --robustness
& $python -m focuslens.benchmark --runs runs/B0 runs/E1 runs/E2 runs/E3 runs/E5 runs/E6
```

`evaluate` menulis ke `reports/results/<EXP>/<split>/`:
- `metrics.json`: accuracy, macro-F1, P/R/F1 per kelas, confusion matrix, baseline "selalu Fokus", error analysis, robustness;
- `confusion_matrix.png`, `curves.png` (loss dan macro-F1 per epoch), `errors.png` (contoh salah);
- `predictions.csv`.

`benchmark` menulis `reports/results/comparison.{md,json}`. Isinya val/test macro-F1, waktu training, jumlah parameter, ukuran model, waktu inferensi CPU per klip, dan FPS.

## Aplikasi

```powershell
& $python -m streamlit run app/streamlit_app.py
```

Buka `http://localhost:8501`.
- **Webcam:** setiap wajah diberi ID sementara. Dengan E6, estimasi muncul setelah ±3 detik lalu terus diperbarui; model lain butuh ±10 detik. Menoleh, mata tertutup, dan wajah tidak terlihat langsung ditandai dengan aturan sederhana, bukan oleh model. Jendela 3 detik menurunkan macro-F1 Test E6 dari 0,452 ke 0,418. Ringkasan sesi per wajah tampil di bawah video dan bisa diunduh sebagai CSV.
- **Upload video:** wajah terbesar dianalisis per jendela 10 detik dengan geser 5 detik.

Checkpoint tidak ada di repo. Latih E6 dengan perintah di atas, atau letakkan `focuslens-e6.pt` dari tim di `models/`. Aplikasi memakai checkpoint di `models/*.pt` atau `runs/*/best.pt`. Bisa juga set `FOCUSLENS_CHECKPOINT` ke path checkpoint tertentu.
