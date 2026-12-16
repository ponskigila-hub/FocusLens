# Run Log

Catatan setiap perintah yang dijalankan beserta hasilnya. Ini menjadi bukti untuk laporan dan AI Usage Log. Entri terbaru ada di bawah.

**Mesin lokal:** AMD Ryzen 5 5600H (12 thread), RAM 23 GB, Windows 11, Python 3.11, PyTorch 2.15.0+cpu, MediaPipe 1.4.0.

---

## 2026-12-16 · Manifest

```powershell
.\focuslens-venv\Scripts\python.exe -m focuslens.manifest
```

| Split | Klip | Fokus | Bosan | Terdistraksi | Dikeluarkan |
|---|---:|---:|---:|---:|---|
| Train | 5.481 | 4.178 | 1.055 | 248 | 1 label tanpa video (`2100552061`); 124 label diambil dari AllLabels |
| Validation | 1.720 | 1.020 | 517 | 183 | 291 label diambil dari AllLabels |
| Test | 1.784 | 1.370 | 326 | 88 | 82 video tanpa label |

Tidak ada peserta yang muncul di dua split. Output: `data/processed/manifest.csv` dan `manifest.json`.

## 2026-12-16 · Tes

```powershell
.\focuslens-venv\Scripts\python.exe -m pytest -q
```

17 passed. Yang dites: pemetaan label, fallback dan pengecualian manifest, penolakan irisan peserta, bentuk output model, bagian backbone yang beku, augmentasi yang konsisten per klip, class weight, crop, dan sampling frame.

## 2026-12-16 · Pilot preprocessing

```powershell
.\focuslens-venv\Scripts\python.exe -m focuslens.preprocess --limit 4
```

- 4 klip per kelas per split, total 36 klip.
- **36/36 ok**, wajah terdeteksi di 16/16 frame pada setiap klip.
- Waktu 39 detik dengan 10 worker, termasuk waktu start proses.
- Statistik crop (min / rata-rata / maks):
  - kecerahan: 49 / 75 / 101;
  - lebar wajah terhadap lebar frame: 0,13 / 0,21 / 0,36;
  - |yaw proxy|: 0,007 / 0,048 / 0,15.
- Cek visual 12 klip: crop wajah rapi dan konsisten antar frame. Salah satu klip memperlihatkan tangan menutupi sebagian wajah, dan crop-nya tetap benar.

## 2026-12-16 · Smoke training B0 (CPU)

```powershell
.\focuslens-venv\Scripts\python.exe -m focuslens.train --exp B0 --epochs 3 --batch 4 --workers 0 --out runs/smoke-B0
```

| Epoch | Train loss | Train F1 | Val loss | Val F1 |
|---:|---:|---:|---:|---:|
| 1 | 1,1119 | 0,2652 | 1,1532 | 0,1667 |
| 2 | 0,8055 | 0,8148 | 1,6599 | 0,1667 |
| 3 | 0,6944 | 0,6278 | 2,3005 | 0,1667 |

- 389.667 parameter, semuanya trainable. Sekitar 4 detik per epoch.
- Data: 12 klip Train dan 12 klip Validation dari pilot.
- **Tujuan run ini hanya membuktikan pipeline berjalan.** Loss train turun, dan checkpoint serta history tersimpan. Angka Validation dengan 12 klip tidak bermakna.
- Folder run sudah dihapus.

## 2026-12-16 · Smoke training E3 (CPU)

```powershell
.\focuslens-venv\Scripts\python.exe -m focuslens.train --exp E3 --limit 24 --epochs 2 --batch 4 --workers 0 --out runs/smoke-E3
```

| Epoch | Train loss | Train F1 | Val loss | Val F1 |
|---:|---:|---:|---:|---:|
| 1 | 0,2507 | 0,3262 | 2,6338 | 0,1667 |
| 2 | 0,0082 | 0,3333 | 3,7196 | 0,1667 |

- 1.198.499 parameter, 622.035 di antaranya trainable (2 blok terakhir MobileNetV3, GRU, head).
- Bobot ImageNet berhasil dimuat. Class weight dihitung sebagai 0,33 / 8,0 / 8,0. Sekitar 13–18 detik per epoch.
- **Hanya bukti bahwa pipeline berjalan.** `--limit 24` mengambil 24 klip Train pertama di manifest, yang hampir semuanya Fokus, sehingga muncul peringatan F1 dari sklearn untuk kelas yang tidak punya sampel.
- Folder run sudah dihapus.

## 2026-12-16 · Cache penuh

```powershell
.\focuslens-venv\Scripts\python.exe -m focuslens.preprocess
```

- **8.985/8.985 klip ok**, tidak ada klip dengan wajah terlalu sedikit.
- Wajah terdeteksi rata-rata di 15,99 dari 16 frame, minimal 9.
- Waktu 875 detik (sekitar 15 menit) dengan 10 worker, sekitar 10 klip/detik. Pilot tampak lebih lambat karena didominasi waktu start proses.
- Ukuran cache 3,8 GB di `data/processed/cache/`. Log ada di `data/processed/preprocess.log`, statistik per klip di `cache/report.csv`.

## 2026-12-16 · EDA

```powershell
.\focuslens-venv\Scripts\python.exe -m focuslens.eda
```

Figur ada di `reports/figures/01–06`, ringkasan angka di `reports/eda_summary.json`. Versi naratifnya ada di `notebooks/01_eda.ipynb`, sudah dieksekusi beserta outputnya. Temuan utama:

- **Imbalance:** perbandingan Fokus : Terdistraksi di Train 16,8 : 1.
- **Konsentrasi peserta:** 5 peserta menyumbang 30,6% klip Terdistraksi (57 dari 70 peserta punya kelas ini). Untuk Fokus angkanya 13,4%.
- **Gender:**
  - klip laki-laki 6.227, perempuan 2.758;
  - proporsi Bosan pada laki-laki 25%, perempuan 12%.
- **Kecerahan:** median kecerahan crop Terdistraksi 75, Fokus 80, Bosan 78.
- **Sudut wajah:** |yaw proxy| median 0,047–0,063, jadi hampir semua wajah frontal. Terdistraksi sedikit lebih menoleh.

## 2026-12-16 · Paket untuk GPU

Dibuat dengan `tar.exe` Windows, mode store karena `.npz` sudah terkompresi. Hasilnya `data/focuslens_gpu_package.zip`, 3,3 GB, berisi 7.201 file `.npz` (Train 5.481 + Validation 1.720) ditambah `manifest.csv` dan `manifest.json`.
