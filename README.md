# FocusLens

FocusLens adalah proyek akhir Deep Learning COMP6826001 BINUS (2026/2027). Proyek ini menguji apakah model video dapat memperkirakan empat tingkat engagement yang dianotasi dalam DAiSEE. Demo menerima video unggahan atau kamera depan dan menampilkan estimasi per track wajah untuk refleksi belajar sukarela.

Prediksi menggambarkan pola visual berdasarkan anotasi dataset. Konsentrasi, motivasi, dan pemahaman siswa memerlukan pengukuran tersendiri. Fokus penggunaan aplikasi adalah refleksi pribadi, dengan keputusan akademik di luar cakupan proyek.

## Progres saat ini

**Phase 5 — Application, persiapan uji webcam fisik di kelas** · Pembaruan 13 Desember 2026

Audit lokal menemukan 9.067 video. Sebanyak 8.985 video lolos pemeriksaan metadata. Ada 82 video Test tanpa label dan 1 entri Train dengan file video hilang. Tidak ditemukan irisan ID peserta dan klip antar-split maupun file video dengan SHA-256 identik. Uji CPU berhasil mendekode dan memverifikasi cache untuk 24 klip Train/Validation.

Semua 9.067 video yang tersedia lolos decoding pada frame awal, tengah, dan akhir. Hasil ini mencakup tiga posisi per video. EDA dan notebook awal sudah tersedia.

**M2 seed 42, epoch 9 tetap dipakai untuk demo.** Checkpoint ini mendapat macro-F1 Validation 0,2993. Pada 1.733 klip Test yang lolos preprocessing, M2 meraih macro-F1 0,2394 dan akurasi 46,22%. Recall Very Low adalah 0/4 dan recall Low 2/76. [Rincian hasil Test](docs/Project_Status.md#7-desember-2026--evaluasi-test-m2)

Evaluasi tambahan mencakup kurva Train/Validation, pengelompokan ulang label, uji ambang kelas rendah, uji pencahayaan, blur, dan resolusi pada Validation, serta perbandingan M2–M6 pada tiga seed. Langkah berikutnya adalah mengukur cakupan deteksi wajah, stabilitas ID, dan latensi pratinjau dari webcam fisik di kelas. [Laporan evaluasi](docs/Model_Results.md)

## Pipeline yang berjalan

| Langkah | Input dan proses | Keluaran |
|---|---|---|
| Audit dan pembagian data | Cocokkan klip dengan label, pertahankan split peserta resmi, dan periksa integritas video. CSV split menjadi sumber utama dan `AllLabels.csv` menjadi cadangan untuk Train/Validation. | Manifest dengan path relatif, sumber label, status per klip, dan ringkasan audit. |
| Eksplorasi data | Ukur distribusi kelas, jumlah peserta, durasi, FPS, resolusi, dan keberhasilan deteksi wajah. | Tabel serta grafik EDA dan catatan pengecualian. |
| Preprocessing dan cache DAiSEE | Ambil 16 posisi yang tersebar merata per klip. Deteksi wajah dengan Haar Cascade, beri margin pada crop, dan resize RGB ke 112 × 112. Klip butuh minimal 8 crop wajah layak. Posisi yang hilang diisi dengan crop terdekat yang tersedia. | Cache sekuens `uint8` untuk training, Validation, dan Test serta catatan klip yang ditolak. |
| Training dan validasi | Normalisasi RGB menurut statistik ImageNet, ekstrak fitur dari setiap frame dengan MobileNetV3-Small, lalu rata-ratakan embedding untuk klasifikasi klip. Bandingkan M0–M2 dengan data dan preprocessing yang sama. | Loss, macro-F1, recall per kelas, konfigurasi, dan checkpoint terbaik berdasarkan macro-F1 Validation. |
| Evaluasi | Pilih checkpoint di Validation, lalu ukur macro-F1, recall per kelas, confusion matrix, dan cakupan preprocessing pada Test. Bandingkan M3–M6 di Validation, termasuk M2–M6 pada tiga seed. | M2 epoch 9 untuk demo, hasil Test, analisis kesalahan, dan hasil uji robustness. |
| Aplikasi · unggahan | BlazeFace mendeteksi wajah dan tracker memberi ID sementara. M2 menilai tiap track pada 16 posisi yang tersebar merata dalam klip. | Pratinjau wajah, engagement per track, dan status kualitas input. |
| Aplikasi · kamera langsung | WebRTC mengirim video ke pratinjau. Worker CPU mengambil frame terbaru yang tersedia untuk BlazeFace, pelacakan, dan Face Landmarker untuk orientasi kepala. Setelah 16 sampel terkumpul, setiap sampel baru menggeser jendela M2 sekitar 10 detik. | Arah kepala saat ini dan engagement yang diperbarui dengan target selang sekitar 0,67 detik. |

Kedua jalur aplikasi memakai input RGB 112 × 112, urutan 16 frame, dan minimal 8 crop layak seperti pelatihan. Perbedaan Haar pada cache dan BlazeFace pada demo dapat menghasilkan cakupan dan crop yang berbeda. Angka Test berasal dari jalur cache DAiSEE. Target memakai empat label asli, yaitu `0` Very Low, `1` Low, `2` High, dan `3` Very High.

### Eksperimen utama

**Judul kerja** — *FocusLens: Estimasi Engagement dari Video Menggunakan MobileNetV3-Small*.

| ID | Layer yang dilatih | Training loss |
|---|---|---|
| M0 | Classifier empat kelas | Cross-entropy |
| M1 | Classifier dan dua blok fitur terakhir | Cross-entropy |
| M2 | Classifier dan dua blok fitur terakhir | Cross-entropy berbobot |

M0–M1 menguji fine-tuning parsial. M1–M2 menguji pembobotan berdasarkan jumlah klip per kelas yang masuk ke training. Ketiga konfigurasi memakai ImageNet V1, agregasi temporal rata-rata, dan validation loss tanpa pembobotan. B0 tetap tersedia sebagai pilot awal dan pembanding opsional bila dilatih dengan protokol yang sama.

### Hasil M6 dan keputusan model demo

M6 memakai arsitektur dan loss berbobot M2 dengan augmentasi khusus Train. Crop, kecerahan, kontras, blur, dan flip diterapkan secara konsisten pada 16 frame dalam setiap klip. M2 dan M6 dibandingkan pada Validation dengan seed 42, 43, dan 44, cache yang sama, 10 epoch, dan batch size 4.

| Metrik Validation | M2 | M6 |
|---|---:|---:|
| Macro-F1, rata-rata ± simpangan baku | 0,2949 ± 0,0038 | 0,2966 ± 0,0087 |
| Akurasi rata-rata | 48,37% | 50,20% |
| Recall gabungan Very Low + Low | 83/528 (15,7%) | 59/528 (11,2%) |
| Recall Very Low | 0/19 pada tiap seed | 0/19 pada tiap seed |
| Selisih rata-rata macro-F1 Train dan Validation di epoch 10 | 0,183 | 0,140 |

**M2 tetap dipakai** karena kenaikan rata-rata macro-F1 M6 sebesar 0,0017 lebih kecil dari variasi antarseed, sementara recall gabungan kelas rendah turun 4,5 poin persentase. M6 memperkecil selisih Train–Validation, tetapi ketiga seed gagal memenuhi kriteria penerimaan. Perbandingan M6 selesai di Validation. Hasil Test yang dilaporkan tetap berasal dari M2 seed 42, epoch 9. [Hasil per seed](docs/Model_Results.md#m6-m2--train-only-augmentation-vs-m2-over-three-seeds)

## Checklist per fase

Centang pekerjaan setelah ada bukti pelaksanaan, misalnya hasil tes, ringkasan audit, checkpoint, atau hasil eksperimen.

### Phase 1 — Project Initialization · Sebagian selesai

- [x] Tinjau brief tugas dan gunakan rubrik BINUS 2026/2027.
- [x] Verifikasi Python 3.11.9 dan dependensi audit di lingkungan lokal CPU.
- [x] Buat README, catatan status, dan log penggunaan AI.
- [ ] Finalisasi konfigurasi proyek dan panduan setup yang bisa direproduksi di Windows dan Colab.
- [x] Verifikasi PyTorch CPU lokal serta kompatibilitas CUDA dan VRAM lewat pilot di mesin training anggota tim.

### Phase 2 — Dataset Engineering · Cache penuh tersedia

- [x] Temukan klip dan label DAiSEE dari tiga split resmi.
- [x] Buat manifest, catat sumber label dan pengecualian, serta cek irisan ID peserta dan klip.
- [x] Uji aturan manifest dan verifikasi bahwa audit ulang menghasilkan output identik.
- [x] Periksa duplikasi file video berdasarkan SHA-256 di seluruh split.
- [x] Uji decoding, sampling frame, crop wajah, dan baca-tulis cache pada subset CPU.
- [x] Periksa decoding tiga posisi di seluruh video yang tersedia.
- [x] Buat EDA dan notebook penelitian awal.
- [x] Buat cache berversi yang bisa melanjutkan pemrosesan dan mencatat status per klip.
- [x] Buat cache Train/Validation penuh dan audit pengecualian per kelas.
- [x] Buat cache Test untuk evaluasi M2 dan catat cakupan preprocessing.

### Phase 3 — Deep Learning · Eksperimen utama selesai

- [x] Implementasikan Custom CNN baseline B0 dengan temporal mean pooling.
- [x] Implementasikan MobileNetV3-Small, konfigurasi M0–M2, loss berbobot, dan penyimpanan checkpoint.
- [x] Jalankan smoke test satu batch M0–M2 pada CPU dengan bobot ImageNet dan cache DAiSEE.
- [ ] Implementasikan resume training.
- [x] Jalankan satu langkah training B0 dan satu epoch pilot pada subset CPU. Muat checkpoint dan verifikasi inferensi di CPU.
- [x] Verifikasi pilot satu epoch B0 di GPU dengan batch size 4.
- [x] Jalankan pilot dua epoch M1 di GPU dan verifikasi checkpoint.
- [x] Profilkan M1 pada cache penuh dengan batch size 4.
- [x] Jalankan eksperimen penuh M0–M2.
- [x] Jalankan M6 dengan augmentasi khusus Train dan lengkapi pembanding M2 untuk tiga seed.

### Phase 4 — Evaluation · Sedang berjalan

- [x] Verifikasi hasil Validation dan pilih checkpoint berdasarkan macro-F1.
- [x] Evaluasi checkpoint terpilih di split Test dan audit cakupan preprocessing.
- [x] Analisis pola kesalahan Test dan faktor yang didukung data. [Laporan analisis M2](docs/Analisis_Kesalahan_M2.md)
- [x] Uji oversampling M3 dan pemeriksaan regresi per kelas di Validation. M2 tetap terpilih. [Hasil M3](docs/Analisis_Kesalahan_M2.md#hasil-eksperimen-m3)
- [x] Uji agregasi temporal dengan GRU M4 dan sensitivitas urutan frame. M2 tetap terpilih. [Hasil M4](docs/Analisis_Kesalahan_M2.md#hasil-eksperimen-m4)
- [x] Uji fitur landmark mata dan kepala pada M5. Macro-F1 naik sedikit, dengan penurunan recall High yang melewati ambang. M2 tetap terpilih. [Hasil M5](docs/Analisis_Kesalahan_M2.md#hasil-eksperimen-m5)
- [x] Bandingkan M2 dan M6 pada tiga seed serta periksa macro-F1 dan recall per kelas. M2 tetap terpilih. [Hasil M6](docs/Model_Results.md#m6-m2--train-only-augmentation-vs-m2-over-three-seeds)
- [x] Buat kurva Train/Validation dan analisis selisih macro-F1. [Kurva training](docs/figures/training_curves.png)
- [x] Uji pengelompokan ulang label, ambang kelas rendah, serta efek kecerahan, blur, dan resolusi. [Laporan evaluasi](docs/Model_Results.md)
- [x] Catat waktu training dan ukur latensi inferensi CPU serta ukuran checkpoint M2.
- [x] Pilih M2 untuk demo dan verifikasi checkpoint dapat dimuat di CPU.
- [ ] Buat contoh Grad-CAM.
- [ ] Lengkapi pembandingan latensi, memori, dan ukuran checkpoint model kandidat pada perangkat dan kondisi yang sama.

### Phase 5 — Application · Sedang berjalan

- [x] Integrasikan checkpoint M2, preprocessing, unggah video, dan pemeriksaan kualitas input ke Streamlit.
- [x] Uji alur aplikasi dan ukur preprocessing serta inferensi di CPU.
- [x] Implementasikan mode video kelas dan kamera langsung dengan beberapa track wajah.
- [x] Gunakan BlazeFace di semua mode demo, kalibrasi orientasi kepala, dan pindahkan analisis ke worker kamera.
- [x] Perbarui engagement kamera melalui jendela bergerak dan verifikasi pembaruan lewat replay 1080p serta tes otomatis.
- [ ] Uji webcam fisik di ruangan demo dan ukur wajah yang terlewat, ID yang putus atau tertukar, cakupan estimasi, dan latensi pratinjau.
- [ ] Kumpulkan bukti evaluasi praktis bersama pengguna yang bersedia.

### Phase 6 — Documentation and Verification · Panduan awal tersedia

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

## Uji MobileNetV3 di CPU

Gunakan pasangan build CPU PyTorch dan TorchVision. Uji lokal memakai PyTorch `2.15.0+cpu` dan TorchVision `0.29.2+cpu`. Bobot ImageNet diunduh saat pertama kali digunakan dan disimpan di direktori `TORCH_HOME`.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
$cache = 'data/processed/frame_cache/GANTI_DENGAN_ID_CACHE'
foreach ($experiment in 'M0', 'M1', 'M2') {
    & .\focuslens-venv\Scripts\python.exe scripts/train_mobilenet.py --experiment $experiment --cache $cache --output "data/processed/runs/mobilenet-$experiment-cpu-smoke" --max-batches 1
}
```

Ganti ID cache dengan nilai dari `build_frame_cache.py` dan gunakan folder output baru saat mengulang. Batas satu batch dipakai untuk verifikasi fungsi. Untuk eksperimen penuh gunakan cache Train/Validation yang sama pada ketiga run, hapus `--max-batches`, dan tetapkan anggaran epoch yang sama.

## Cache Train/Validation penuh

Jalankan builder tanpa batas per kelas. Opsi `--workers` memproses beberapa klip sekaligus. Gunakan perintah yang sama untuk melanjutkan run yang terputus. Setelah selesai, masukkan path cache yang dicetak builder ke perintah audit.

```powershell
& .\focuslens-venv\Scripts\python.exe -u scripts/build_frame_cache.py --workers 8
$cache = 'data/processed/frame_cache/GANTI_DENGAN_ID_CACHE'
& .\focuslens-venv\Scripts\python.exe -m scripts.audit_frame_cache --cache $cache
```

Audit mencocokkan laporan dan arsip cache dengan manifest, memeriksa ulang bentuk serta tipe array, dan menyimpan jumlah klip yang lolos atau ditolak per kelas di `data/processed/audit/frame_cache.json`.

## Evaluasi Test M2

Jalankan dari root proyek dengan checkpoint M2 yang sudah dipilih di Validation. Ganti path cache bila diperlukan dan gunakan nama output baru bila mengulang.

```powershell
& .\focuslens-venv\Scripts\python.exe -u scripts/build_frame_cache.py --splits Test --workers 8
& .\focuslens-venv\Scripts\python.exe -m scripts.evaluate_mobilenet --checkpoint data/processed/runs/mobilenet-full-20261206/M2-full/best.pt --cache data/processed/frame_cache/f40f993aef2e6c1d --output data/processed/evaluation/m2-epoch9-test.json
```

## Menjalankan demo lokal

Gunakan virtual environment dengan PyTorch, TorchVision, NumPy, dan OpenCV. Instal dependensi demo dari bagian aset di bawah. Aplikasi memuat `data/processed/runs/mobilenet-full-20261206/M2-full/best.pt` untuk M2 epoch 9. Jika checkpoint disimpan di lokasi lain, atur `FOCUSLENS_CHECKPOINT` ke path tersebut. Untuk menjalankan demo cukup siapkan checkpoint dan aset detektor. Dataset dan cache dipakai untuk eksperimen dan evaluasi DAiSEE.

Di Git Bash pada Windows, jalankan dari root proyek.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ./focuslens-venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Perintah PowerShell berikut menjalankan demo yang sama.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& .\focuslens-venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Buka alamat yang dicetak Streamlit, biasanya `http://127.0.0.1:8501`. Pilih salah satu mode.

- **Video kelas.** Unggah klip sekitar 10 detik dari satu kamera tetap. Aplikasi menampilkan satu frame dengan kotak wajah dan tabel estimasi per ID track.
- **Kamera langsung.** Mode ini memakai `streamlit-webrtc` 0.79.1. Jalankan aplikasi pada komputer yang terhubung ke kamera, pilih kamera dari pengaturan komponen, lalu klik **Mulai kamera** dan izinkan akses video. Hadap depan sebentar agar lima pengukuran stabil menjadi acuan tiap ID. Jika posisi acuannya meleset, hadap depan dan klik **Kalibrasi ulang arah depan**. Pemeriksaan arah kepala menargetkan satu pembaruan setiap 0,18 detik. Engagement memakai 16 sampel dari sekitar 10 detik terakhir. Setelah pengumpulan awal, satu sampel baru menggantikan yang paling lama dengan target pembaruan sekitar 0,67 detik, sesuai ketersediaan frame dan kapasitas CPU.
- **Satu wajah.** Unggah klip sekitar 10 detik untuk melihat empat skor kelas, kualitas deteksi wajah, dan timing CPU.

Untuk demo kelas, letakkan kamera di tengah bagian depan ruangan dan arahkan ke beberapa peserta yang bersedia. Usahakan wajah tidak saling tertutup. Aplikasi menggunakan ID sementara berdasarkan posisi. Track ambigu atau dengan kurang dari 8 frame layak tidak diberi estimasi. Prediksi M2 memakai kotak wajah minimal 40 × 40 piksel pada frame sumber. Ketepatan klasifikasi dalam satu ruangan masih perlu dievaluasi. [Catatan uji demo kelas](docs/Project_Status.md#7-desember-2026--demo-kamera-kelas)

Buka **Apa arti hasil ini?** di aplikasi untuk melihat padanan empat kelas. Contohnya, **#2 Tinggi** berarti pola visual wajah pada track #2 paling mirip kelas `High` di DAiSEE pada jendela itu, menurut model.

**Keterlihatan wajah 75% (12/16)** berarti detektor menemukan wajah pada 12 dari 16 sampel. Kolom **Arah kepala saat ini** mengikuti pengukuran terbaru. Label **Engagement realtime** di sekitar kotak wajah dan di tabel menampilkan estimasi M2 dari jendela bergerak sekitar 10 detik. Label tetap tampil saat peserta menoleh selama wajah masih terdeteksi dan track memenuhi syarat. Jika wajah hilang, estimasi disembunyikan. Jika wajah kembali dalam sekitar tiga detik dengan posisi yang cocok dan tanpa benturan track, ID dapat dipakai kembali. Model menunggu minimal delapan frame wajah layak yang baru sebelum menampilkan estimasi lagi.

Overlay kamera menampilkan **Menghadap depan** atau **Menoleh** dari pengukuran terbaru. Perubahan relatif terhadap posisi acuan sebesar 12° ke samping atau 16° ke atas/bawah pada dua pengukuran berturut-turut memicu label **Menoleh**. Ambang kembali ke arah depan lebih rendah agar label tidak berkedip. Pengukuran ini memakai orientasi kepala.

### Aset deteksi dan pengujian kamera

Semua mode demo memakai BlazeFace. Mode kamera memakai Face Landmarker untuk orientasi kepala. Di mesin baru, instal dependensi dan unduh kedua aset sebelum menjalankan demo. Versi di bawah sesuai lingkungan lokal yang diuji.

```bash
./focuslens-venv/Scripts/python.exe -m pip install streamlit==1.67.0 streamlit-webrtc==0.79.1 mediapipe==1.2.3
mkdir -p data/processed/models
curl -fL 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite' -o data/processed/models/blaze_face_full_range.tflite
curl -fL 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o data/processed/models/face_landmarker.task
```

1. Buka **Kamera langsung**, hadap depan hingga posisi acuan terbentuk, lalu tunggu ringkasan pertama sekitar 10 detik.
2. Menoleh sebentar lalu kembali menghadap depan. Selama wajah masih terdeteksi, periksa perubahan status pada kotak wajah dan keberadaan estimasi engagement di tabel.
3. Cek resolusi masukan di bawah kamera. Browser meminta 1280 × 720 pada 15 fps sebagai preferensi. Deteksi dan prediksi berjalan di luar alur pratinjau dan mengambil sampel terbaru yang tersedia saat CPU sibuk.

Benchmark CPU berikut mengukur jalur klip DAiSEE dengan Haar. Untuk hasil jalur kamera BlazeFace, lihat [replay kamera](docs/Project_Status.md#pembaruan-engagement-selama-kamera-berjalan). Gunakan nama output baru jika file sudah ada.

```powershell
& .\focuslens-venv\Scripts\python.exe -m scripts.benchmark_demo_cpu --output data/processed/evaluation/m2-demo-cpu-benchmark.json
```

Lihat [status proyek dan keputusan audit](docs/Project_Status.md) serta [log penggunaan AI](docs/AI_Usage_Log.md).
