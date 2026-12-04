# FocusLens

FocusLens adalah proyek akhir Deep Learning COMP6826001 BINUS (2026/2027). Proyek ini menguji apakah model video dapat memperkirakan empat tingkat engagement yang dianotasi dalam DAiSEE. Aplikasi yang direncanakan akan menerima unggahan video atau input webcam dan menampilkan perkiraan engagement serta ringkasan sesi untuk refleksi belajar sukarela.

Prediksi menggambarkan pola visual berdasarkan anotasi dataset. Konsentrasi, motivasi, dan pemahaman siswa memerlukan pengukuran tersendiri. Fokus penggunaan aplikasi adalah refleksi pribadi, dengan keputusan akademik di luar cakupan proyek.

## Progres saat ini

**Phase 3 — Deep Learning, pilot B0 di GPU selesai** · Pembaruan 4 Desember 2026

Audit lokal menemukan 9.067 video. Sebanyak 8.985 video lolos pemeriksaan metadata. Ada 82 video Test tanpa label dan 1 entri Train dengan file video hilang. Tidak ditemukan irisan ID peserta dan klip antar-split maupun file video dengan SHA-256 identik. Uji CPU berhasil mendekode dan memverifikasi cache untuk 24 klip Train/Validation.

Semua 9.067 video yang tersedia lolos decoding pada frame awal, tengah, dan akhir. Hasil ini mencakup tiga posisi per video. EDA dan notebook awal sudah tersedia.

Pilot B0 di RTX 3060 berhasil menjalankan satu epoch dengan batch size 4 pada 32 klip Train dan 32 Validation. Checkpoint berhasil dimuat ulang untuk inferensi CPU. Langkah berikutnya adalah menyiapkan DAiSEE lengkap pada mesin training, membuat cache Train/Validation penuh, dan mengukur throughput setelah warm-up. [Panduan GPU](docs/GPU_Handoff.md)

## Pipeline yang direncanakan

| Langkah | Input dan proses | Keluaran |
|---|---|---|
| Audit dan pembagian data | Cocokkan klip dengan label, pertahankan split peserta resmi, dan periksa integritas video. CSV split menjadi sumber utama dan `AllLabels.csv` menjadi cadangan untuk Train/Validation. | Manifest dengan path relatif, sumber label, status per klip, dan ringkasan audit. |
| Eksplorasi data | Ukur distribusi kelas, jumlah peserta, durasi, FPS, resolusi, dan keberhasilan deteksi wajah. | Tabel serta grafik EDA dan catatan pengecualian. |
| Preprocessing dan cache | Sampling seragam 16 frame, deteksi serta crop wajah, penanganan frame bermasalah, dan resize RGB ke 112 × 112 sebagai konfigurasi awal. | Cache sekuens `uint8` dan input model berbentuk `[batch, frames, channels, height, width]`. |
| Training dan validasi | Bandingkan Custom CNN, MobileNetV3-Small, dan MobileNetV3-Small + LSTM. Terapkan augmentasi konsisten antar-frame hanya saat training. Pilih konfigurasi dan checkpoint dari validation. | Kurva loss dan metrik, konfigurasi eksperimen, serta checkpoint yang bisa dilanjutkan. |
| Evaluasi | Gunakan test setelah konfigurasi dikunci. Ukur macro-F1, recall per kelas, confusion matrix, ketahanan terhadap perubahan visual, dan biaya komputasi. | Perbandingan performa, analisis kesalahan, dan dasar pemilihan model aplikasi. |
| Aplikasi | Jalankan preprocessing yang kompatibel dan inferensi dari checkpoint terlatih melalui Streamlit. Ukur latensi CPU dan evaluasi alur dengan pengguna yang bersedia. | Perkiraan engagement, ringkasan sesi, dan bukti evaluasi praktis. |

Model menerima frame RGB. CSV menyediakan label dan metadata pendukung. Target Engagement memakai empat label DAiSEE asli, yaitu `0` Very Low, `1` Low, `2` High, dan `3` Very High.

### Rencana eksperimen

| ID | Model | Augmentasi | Loss berbobot | Backbone |
|---|---|---|---|---|
| B0 | Custom CNN + temporal mean pooling | Tidak | Tidak | Dilatih dari awal |
| E1 | Custom CNN + temporal mean pooling | Ya | Tidak | Dilatih dari awal |
| E2 | MobileNetV3-Small + temporal mean pooling | Ya | Tidak | Pretrained, dibekukan |
| E3 | MobileNetV3-Small + LSTM | Ya | Tidak | Pretrained, dibekukan |
| E4 | MobileNetV3-Small + LSTM | Ya | Ya | Pretrained, dibekukan |
| E5 | MobileNetV3-Small + LSTM | Ya | Ya | Pretrained, fine-tuning parsial |

B0–E1 menguji augmentasi, E2–E3 menguji agregasi temporal, E3–E4 menguji loss berbobot, dan E4–E5 menguji fine-tuning parsial. E1–E2 membandingkan dua pendekatan yang berbeda dalam arsitektur dan inisialisasi. Bobot kelas akan dihitung dari label Train.

## Checklist per fase

Centang pekerjaan setelah ada bukti pelaksanaan, misalnya hasil tes, ringkasan audit, checkpoint, atau hasil eksperimen.

### Phase 1 — Project Initialization · Sebagian selesai

- [x] Tinjau brief tugas dan gunakan rubrik BINUS 2026/2027.
- [x] Verifikasi Python 3.11.9 dan dependensi audit di lingkungan lokal CPU.
- [x] Buat README, catatan status, dan log penggunaan AI.
- [ ] Finalisasi konfigurasi proyek dan panduan setup yang bisa direproduksi di Windows dan Colab.
- [ ] Verifikasi PyTorch CPU lokal serta kompatibilitas CUDA dan VRAM pada mesin training anggota tim.

### Phase 2 — Dataset Engineering · Pipeline teruji pada subset

- [x] Temukan klip dan label DAiSEE dari tiga split resmi.
- [x] Buat manifest, catat sumber label dan pengecualian, serta cek irisan ID peserta dan klip.
- [x] Uji aturan manifest dan verifikasi bahwa audit ulang menghasilkan output identik.
- [x] Periksa duplikasi file video berdasarkan SHA-256 di seluruh split.
- [x] Uji decoding, sampling frame, crop wajah, dan baca-tulis cache pada subset CPU.
- [x] Periksa decoding tiga posisi di seluruh video yang tersedia.
- [x] Buat EDA dan notebook penelitian awal.
- [x] Buat cache berversi yang bisa melanjutkan pemrosesan dan mencatat status per klip.
- [ ] Buat cache Train/Validation penuh dan audit pengecualian per kelas.

### Phase 3 — Deep Learning · Sedang berjalan

- [x] Implementasikan Custom CNN baseline B0 dengan temporal mean pooling.
- [ ] Implementasikan MobileNetV3-Small dan MobileNetV3-Small + LSTM.
- [ ] Siapkan konfigurasi B0–E5, loss berbobot, checkpoint, dan resume training.
- [x] Jalankan satu langkah training B0 dan satu epoch pilot pada subset CPU. Muat checkpoint dan verifikasi inferensi di CPU.
- [x] Verifikasi pilot satu epoch B0 di GPU dengan batch size 4.
- [ ] Profilkan batch size dan throughput setelah warm-up, lalu jalankan eksperimen B0–E5.

### Phase 4 — Evaluation · Belum dimulai

- [ ] Analisis kurva train/validation, overfitting, dan hasil test setelah konfigurasi dikunci.
- [ ] Bandingkan macro-F1 dan recall per kelas, analisis pola kesalahan, dan buat contoh Grad-CAM.
- [ ] Uji robustness dan ukur latensi, memori, ukuran model, serta waktu training.
- [ ] Pilih model deployment berdasarkan trade-off dan ekspor checkpoint.

### Phase 5 — Application · Belum dimulai

- [ ] Integrasikan checkpoint dan preprocessing ke aplikasi Streamlit.
- [ ] Implementasikan inferensi video unggahan dan webcam, pemeriksaan kualitas input, serta ringkasan sesi.
- [ ] Uji inferensi pada laptop CPU dan validasi alur aplikasi.
- [ ] Kumpulkan bukti evaluasi praktis bersama pengguna yang bersedia.

### Phase 6 — Documentation and Verification · Belum dimulai

- [ ] Lengkapi panduan menjalankan training, evaluasi, dan aplikasi.
- [ ] Susun laporan teknis sesuai rubrik 2026/2027 dengan hasil eksperimen dan evaluasi praktis.
- [ ] Finalisasi log penggunaan AI dan bukti verifikasi hasil bantuannya.
- [ ] Verifikasi reproduksibilitas dan inferensi dari checkpoint, lalu cocokkan kedua deliverable dengan rubrik.

## Menjalankan audit di Windows

Jalankan dari root FocusLens. Audit memakai pustaka standar Python dan sudah dijalankan dengan Python 3.11.9 pada CPU. Tes memerlukan pytest di virtual environment.

```powershell
& .\focuslens-venv\Scripts\python.exe scripts/audit_dataset.py
& .\focuslens-venv\Scripts\python.exe scripts/check_video_duplicates.py
& .\focuslens-venv\Scripts\python.exe scripts/smoke_preprocess.py
& .\focuslens-venv\Scripts\python.exe scripts/audit_video_decode.py
& .\focuslens-venv\Scripts\python.exe scripts/dataset_eda.py
& .\focuslens-venv\Scripts\python.exe -m pytest tests -q
```

Susunan input yang diharapkan adalah `data/raw/DAiSEE/DataSet` dan `data/raw/DAiSEE/Labels`. Gunakan `--root` jika dataset berada di lokasi lain. Gunakan `--output` untuk mengganti direktori hasil. Audit menyimpan `manifest.csv` dan `summary.json` secara lokal di `data/processed/audit`.

Anggota tim perlu menyiapkan salinan DAiSEE sendiri sesuai ketentuan akses dataset. Folder `data/` dan virtual environment lokal diabaikan Git. [Sumber resmi DAiSEE](https://people.iith.ac.in/vineethnb/resources/daisee/)

Pemeriksaan hash menghasilkan `data/processed/audit/duplicates.json`. Uji subset memerlukan OpenCV dan NumPy, serta menyimpan ringkasan per klip dan cache di `data/processed/smoke/v1/`.

Audit decoding memakai OpenCV dan menulis `data/processed/audit/decode.csv`. EDA memakai Matplotlib dan menyimpan grafik serta ringkasan di `data/processed/eda/`. Buka [notebook EDA](notebooks/focuslens_eda.ipynb) setelah menjalankan audit metadata dan decoding untuk melihat hasilnya di Jupyter.

## Uji B0 di CPU

Siapkan PyTorch CPU di virtual environment. Gunakan path cache yang dicetak oleh perintah pertama untuk nilai `--cache`.

```powershell
& .\focuslens-venv\Scripts\python.exe scripts/build_frame_cache.py --limit-per-class 8
& .\focuslens-venv\Scripts\python.exe scripts/train_b0.py --cache <path-cache> --output data/processed/runs/b0-cpu-smoke --max-batches 1
```

Uji ini memeriksa jalur frame ke loss, optimizer, checkpoint, dan validation. Gunakan direktori output baru untuk tiap run yang ingin disimpan.

Lihat [status proyek dan keputusan audit](docs/Project_Status.md) serta [log penggunaan AI](docs/AI_Usage_Log.md).
