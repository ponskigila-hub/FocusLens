# FocusLens

FocusLens adalah proyek akhir Deep Learning COMP6826001 BINUS. Tujuannya adalah **klasifikasi biner engagement visual** dari cuplikan video wajah. Demo Streamlit menampilkan **Low** atau **High** untuk setiap wajah yang punya cukup frame layak.

| Label target | Anotasi asal DAiSEE |
|---|---|
| Low | Very Low + Low |
| High | High + Very High |

Label menggambarkan estimasi pola visual. Konsentrasi, pemahaman, dan keputusan akademik memerlukan bukti terpisah.

## Progres

**Phase 5 · Demo biner dan persiapan uji webcam kelas**. Model utama memakai encoder video MobileNetV3-Small yang diadaptasi pada DAiSEE dan head biner yang dilatih dengan label Low/High. Kedua skor keluar langsung dari head biner.

- [x] Audit video, label, dan pemisahan peserta DAiSEE.
- [x] Buat cache klip dan audit cakupan preprocessing.
- [x] Latih head biner dengan bobot High:Low 1:1 dan 1:2. Lakukan perbandingan metode tambahan di Validation.
- [x] Pilih head biner dari Validation dan ekspor checkpoint untuk aplikasi.
- [x] Evaluasi model biner terpilih pada klip Test dan bandingkan dengan baseline.
- [x] Integrasikan dua skor dan dua label di unggahan video dan kamera.
- [ ] Uji webcam fisik bersama beberapa peserta. Ukur wajah yang terlewat, ID yang putus atau tertukar, cakupan estimasi, dan latensi.
- [ ] Finalisasi laporan, bukti demo, dan verifikasi setup bersih.

## Pipeline biner

1. **Audit dan cache DAiSEE.** Pertahankan split berdasarkan peserta. Ambil 16 posisi merata dalam klip, deteksi dan crop wajah dengan Haar Cascade, lalu resize ke RGB 112 × 112. Klip memerlukan minimal delapan crop layak. Posisi tanpa crop diisi memakai crop terdekat dalam klip.
2. **Bentuk target Low dan High.** Label 0–1 menjadi Low dan 2–3 menjadi High. Cache menyimpan label sumber untuk audit. Setelah preprocessing, Train berisi 241 Low dan 5.193 High, Validation 176 Low dan 1.476 High, serta Test 80 Low dan 1.653 High.
3. **Latih dan pilih model.** Encoder MobileNetV3-Small dari M2 epoch 9 dibekukan. Rata-rata embedding dari 16 frame dinormalisasi memakai statistik Train, lalu head linear dua keluaran dilatih memakai cross-entropy. Bandingkan bobot High:Low **1:1** dan **1:2**. Pilih head dengan macro-F1 Validation tertinggi di antara dua model biner langsung. Batas generalisasi tetap terlihat karena data sangat timpang.
4. **Evaluasi.** Validasi bahwa checkpoint ekspor menghasilkan confusion matrix yang sama dengan catatan Validation. Ukur macro-F1, akurasi, precision, recall, dan false positive pada Test. Gunakan baseline selalu High dan hasil pengelompokan keluaran M2 sebagai konteks.
5. **Demo.** BlazeFace mendeteksi wajah dan tracker memberi ID sementara. Mode kamera memakai Face Landmarker untuk menunjukkan arah kepala secara terpisah. Prediksi engagement memakai jendela bergerak sekitar 10 detik dan menargetkan pembaruan setiap 0,67 detik setelah estimasi pertama. Perbedaan detektor dan kondisi kamera memerlukan pengujian kelas tersendiri.

## Evaluasi

Head **1:2** meraih macro-F1 **0,5428** di Validation dan **0,4762** di Test. Dari 80 klip Low di Test, model mengenali **5** dengan **192 false positive**. Baseline selalu High mendapat macro-F1 **0,4882**. Lihat [evaluasi klasifikasi biner](docs/Binary_Evaluation.md) untuk tabel lengkap dan [riwayat eksperimen](docs/Model_Results.md) untuk pengembangan encoder.

## Menjalankan demo lokal

Jalankan dari root proyek. Contoh berikut memakai Git Bash di Windows. Siapkan virtual environment Python dengan PyTorch, TorchVision, NumPy, dan OpenCV. Instal dependensi demo dan unduh aset kamera.

```bash
./focuslens-venv/Scripts/python.exe -m pip install streamlit==1.67.0 streamlit-webrtc==0.79.1 mediapipe==1.2.3
mkdir -p data/processed/models
curl -fL 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite' -o data/processed/models/blaze_face_full_range.tflite
curl -fL 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o data/processed/models/face_landmarker.task
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ./focuslens-venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Simpan checkpoint biner hasil ekspor di `data/processed/models/focuslens-binary.pt`. Untuk lokasi lain, set `FOCUSLENS_CHECKPOINT` ke file ekspor yang sesuai. Dataset dan cache dipakai untuk training dan evaluasi. Untuk menjalankan demo, cukup siapkan kode, dependensi, checkpoint biner, dan aset kamera.

Buka `http://127.0.0.1:8501` dan pilih **Video kelas**, **Kamera langsung**, atau **Satu wajah**. Untuk kamera, hadap depan sebentar saat mulai dan tunggu sekitar 10 detik untuk estimasi pertama. Jika acuan arah kepala meleset, klik **Kalibrasi ulang arah depan**. Tanda — berarti estimasi belum tersedia.

## Reproduksi

Siapkan DAiSEE di `data/raw/DAiSEE/`. Untuk audit dan pembuatan cache, jalankan dari root proyek dengan interpreter environment yang sesuai.

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
& $python scripts/audit_dataset.py
& $python scripts/audit_video_decode.py
& $python scripts/build_frame_cache.py --splits Train Validation Test --workers 8
```

Gunakan path cache yang dicetak builder. Contoh berikut memakai cache lokal. Untuk mereproduksi head, siapkan juga checkpoint encoder sumber M2 di `data/processed/runs/mobilenet-full-20261206/M2-full/best.pt` atau berikan `--checkpoint`. Gunakan direktori output baru jika mengulang.

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$cache = 'data/processed/frame_cache/f40f993aef2e6c1d'
$heads = 'data/processed/runs/binary-heads-reproduction'
$output = 'data/processed/runs/binary-evaluation-reproduction'
& $python -m scripts.train_binary_heads --cache $cache --output $heads
& $python -m scripts.evaluate_binary --run $heads --cache $cache --output $output
```

Ekspor membuat `focuslens-binary.pt` dan `evaluation.json`. M2 hanya diperlukan untuk reproduksi atau ekspor dari head. Dataset, cache, dan checkpoint berada di `data/` yang diabaikan Git.

## File utama

| File | Peran |
|---|---|
| `app.py` | Demo Streamlit untuk unggahan dan kamera |
| `scripts/train_binary_heads.py` | Pemetaan label dan pelatihan head biner |
| `scripts/evaluate_binary.py` | Pemilihan head, ekspor model, dan evaluasi Test |
| `scripts/demo_inference.py` | Pemuatan checkpoint dan prediksi Low/High |
| `scripts/classroom_camera.py`, `scripts/classroom_inference.py` | Analisis video, tracking, dan inferensi realtime |
| `docs/Binary_Evaluation.md` | Evaluasi biner utama |
| `docs/Model_Results.md`, `docs/Project_Status.md` | Riwayat eksperimen, audit dataset, dan bukti awal demo |

Jalankan tes dengan `python -m pytest -q` dari environment proyek.
