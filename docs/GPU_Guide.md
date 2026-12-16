# Panduan Training di GPU (RTX 3060)

Panduan ini untuk teman yang menjalankan training. Dataset mentah DAiSEE (15 GB) **tidak diperlukan**. Yang dibutuhkan hanya kode, manifest, dan cache wajah hasil preprocessing.

## Yang dikirim ke pemilik GPU

| Item | Cara kirim |
|---|---|
| Kode branch `v2` | Teman menjalankan `git clone -b v2 https://github.com/ponskigila-hub/FocusLens.git`. Pastikan branch `v2` sudah di-push. |
| `focuslens_gpu_package.zip` (3,3 GB) | Drive atau flashdisk. Ada di `data/focuslens_gpu_package.zip` di laptop pemilik proyek. Isinya `manifest.csv` dan cache wajah Train (5.481 klip) serta Validation (1.720 klip). |

Ekstrak zip **di root proyek** (folder hasil `git clone`), supaya muncul `data/processed/manifest.csv` dan `data/processed/cache/{Train,Validation}/`:

```powershell
tar -xf focuslens_gpu_package.zip
```

Cache Test tidak perlu dikirim. Evaluasi Test dijalankan di laptop pemilik proyek.

DAiSEE punya ketentuan akses sendiri. Pastikan teman termasuk anggota tim yang berhak memakai dataset ini, dan cache tidak dibagikan ke pihak lain.

## 1. Setup (sekali)

Butuh Python 3.11 dan driver NVIDIA terbaru. Jalankan dari root proyek di PowerShell:

```powershell
py -3.11 -m venv focuslens-venv
.\focuslens-venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\focuslens-venv\Scripts\python.exe -m pip install -r requirements.txt
.\focuslens-venv\Scripts\python.exe -m pip install -e .
.\focuslens-venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

Baris terakhir harus mencetak `True` dan `NVIDIA GeForce RTX 3060`. Kalau mencetak `False`, PyTorch yang terpasang adalah versi CPU. Instal ulang dengan index URL CUDA yang sesuai dengan driver; lihat pytorch.org.

Lalu jalankan tes:

```powershell
.\focuslens-venv\Scripts\python.exe -m pytest -q
```

Model pretrained (MobileNetV3, EfficientNet) mengunduh bobot ImageNet dari PyTorch saat pertama dipakai, jadi butuh internet sekali.

## 2. Uji cepat (sekitar 1–2 menit)

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
& $python -m focuslens.train --exp E3 --limit 64 --epochs 1 --out runs/smoke-E3
```

Pastikan tidak ada error dan `runs/smoke-E3/` berisi `config.json`, `history.json`, `best.pt`, dan `summary.json`. Folder smoke boleh dihapus setelahnya.

Kalau muncul *CUDA out of memory*, tambahkan `--batch 8` ke semua perintah di bawah. Kalau DataLoader error atau macet di Windows, tambahkan `--workers 0`.

## 3. Training penuh

Jalankan berurutan, satu per satu. Tiap run berhenti otomatis kalau macro-F1 Validation tidak membaik selama 5 epoch (maksimal 25 epoch).

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
New-Item -ItemType Directory -Force runs | Out-Null
& $python -m focuslens.train --exp B0 --out runs/B0 *>&1 | Tee-Object runs/B0.log
& $python -m focuslens.train --exp E1 --out runs/E1 *>&1 | Tee-Object runs/E1.log
& $python -m focuslens.train --exp E2 --out runs/E2 *>&1 | Tee-Object runs/E2.log
& $python -m focuslens.train --exp E3 --out runs/E3 *>&1 | Tee-Object runs/E3.log
```

E4 (EfficientNet-B0) opsional. Jalankan hanya kalau masih ada waktu:

```powershell
& $python -m focuslens.train --exp E4 --out runs/E4 *>&1 | Tee-Object runs/E4.log
```

Jangan mengubah argumen lain (LR, epoch, seed) tanpa memberi tahu pemilik proyek, karena perbandingan antar-eksperimen harus memakai setting yang sama. Kalau terpaksa memakai `--batch 8`, pakai untuk **semua** run.

| Skenario | Isi |
|---|---|
| B0 | CNN kecil dari nol + rata-rata frame (baseline) |
| E1 | MobileNetV3-Small pretrained + rata-rata frame |
| E2 | E1 + GRU temporal |
| E3 | E2 + class-weighted loss + augmentasi |
| E4 | E3 dengan EfficientNet-B0 |

## 4. Yang dikirim balik

Zip seluruh folder `runs/` (tanpa `smoke-*`), yang berisi:

- `runs/<EXP>/config.json`, `history.json`, `summary.json`, `best.pt`
- `runs/<EXP>.log`

Tambahkan catatan singkat:
- spesifikasi mesin (GPU, RAM, CPU);
- batch size yang dipakai;
- apakah ada error atau run yang diulang.
