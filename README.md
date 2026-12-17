# FocusLens

FocusLens adalah proyek akhir Deep Learning COMP6826001 BINUS. Sistem ini memantau wajah mahasiswa lewat webcam dan menampilkan estimasi status **Fokus**, **Bosan**, atau **Terdistraksi** untuk dosen pada kuliah online atau presentasi.

Model dilatih pada [DAiSEE](https://arxiv.org/abs/1609.01885). Kelas dibentuk dari label afek DAiSEE dengan aturan berikut:

| Kelas | Aturan |
|---|---|
| Terdistraksi | Engagement ≤ 1 |
| Bosan | Engagement ≥ 2 dan Boredom ≥ 2 |
| Fokus | sisanya |

Label hanya menggambarkan pola visual dalam klip 10 detik. Label ini bukan penilaian konsentrasi atau kemampuan mahasiswa.

Rencana dan progres ada di [docs/PLAN.md](docs/PLAN.md). Panduan training di GPU ada di [docs/GPU_Guide.md](docs/GPU_Guide.md).

## Setup

Python 3.11. Jalankan dari root proyek.

```powershell
py -3.11 -m venv focuslens-venv
.\focuslens-venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\focuslens-venv\Scripts\python.exe -m pip install -r requirements.txt
.\focuslens-venv\Scripts\python.exe -m pip install -e .
```

Untuk GPU, ganti index URL PyTorch dengan build CUDA. Lihat [panduan GPU](docs/GPU_Guide.md).

## Data

Letakkan DAiSEE di `data/raw/DAiSEE/`, dengan subfolder `DataSet/` dan `Labels/`. Folder `data/` dan `models/` diabaikan Git.

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
& $python -m focuslens.manifest
& $python -m pytest
```

`focuslens.manifest` menulis `data/processed/manifest.csv` dan ringkasannya di `manifest.json`.

## Preprocessing

Unduh detektor wajah BlazeFace (short range) dari MediaPipe:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite -o models/blaze_face_short_range.tflite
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
& $python -m ipykernel install --user --name focuslens --display-name "FocusLens (venv)"
```

Perintah pertama menulis figur ke `reports/figures/` dan ringkasan ke `reports/eda_summary.json`. Perintah kedua mendaftarkan kernel venv (cukup sekali), supaya `notebooks/01_eda.ipynb` bisa dibuka dengan kernel **FocusLens (venv)**.

Semua run dan hasilnya dicatat di [docs/Run_Log.md](docs/Run_Log.md).

## Training

Training dijalankan di GPU. Lihat [docs/GPU_Guide.md](docs/GPU_Guide.md). Hasilnya berupa folder `runs/<EXP>/` berisi `best.pt`, `history.json`, `config.json`, dan `summary.json`.

## Evaluasi dan perbandingan

```powershell
& $python -m focuslens.evaluate --run runs/E3 --split Test --robustness
& $python -m focuslens.benchmark --runs runs/B0 runs/E1 runs/E2 runs/E3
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
- **Webcam:** setiap wajah diberi ID sementara. Status muncul setelah 16 crop terkumpul (±10 detik), lalu diperbarui tiap 2 detik.
- **Upload video:** wajah terbesar dianalisis per jendela 10 detik dengan geser 5 detik.

Aplikasi memakai checkpoint di `models/*.pt` atau `runs/*/best.pt`. Bisa juga set `FOCUSLENS_CHECKPOINT` ke path checkpoint tertentu.
