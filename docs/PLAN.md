# Rencana FocusLens v2

Target: deliverable sesi 13, yaitu repo + aplikasi, slide presentasi, dan video demo 1 menit. Laporan dan user testing menyusul.

## Keputusan yang sudah diambil

- **Dataset:** DAiSEE, dengan split resmi per peserta.
- **Kelas** (pemetaan A dari label afek DAiSEE):
  - Engagement ≤ 1 → **Terdistraksi**
  - selain itu, Boredom ≥ 2 → **Bosan**
  - sisanya → **Fokus**
- **Kenapa "Bosan", bukan "Ngantuk":** DAiSEE tidak punya label kantuk. Boredom adalah afek, bukan tanda fisik seperti mata tertutup atau menguap.
- **Metode:** wajah per frame → CNN → agregasi temporal → 3 kelas. Training dijalankan di RTX 3060.
- **Metrik utama:** macro-F1, karena kelas sangat timpang. Accuracy tetap dilaporkan.

| Split | Fokus | Bosan | Terdistraksi | Total | Peserta |
|---|---:|---:|---:|---:|---:|
| Train | 4.178 | 1.055 | 248 | 5.481 | 70 |
| Validation | 1.020 | 517 | 183 | 1.720 | 22 |
| Test | 1.370 | 326 | 88 | 1.784 | 21 |

## 1. Struktur folder

```
FocusLens/
├── app/streamlit_app.py      # webcam + upload video → status per wajah
├── src/focuslens/
│   ├── labels.py             # pemetaan A, satu sumber kebenaran
│   ├── manifest.py           # gabung CSV label + video di disk → manifest.csv
│   ├── preprocess.py         # sampling frame, deteksi & crop wajah → cache .npz
│   ├── dataset.py            # torch Dataset, normalisasi, augmentasi
│   ├── models.py             # BaselineCNN, PretrainedPool, PretrainedGRU
│   ├── train.py              # training + history.json per epoch + checkpoint terbaik
│   ├── evaluate.py           # metrik, confusion matrix, kurva, prediksi per klip
│   ├── benchmark.py          # params, ukuran, waktu inferensi CPU/GPU, FPS end-to-end
│   └── inference.py          # dipakai bersama oleh app dan evaluate
├── notebooks/01_eda.ipynb    # EDA, memanggil fungsi dari src/
├── tests/                    # tes kecil: pemetaan label, bentuk tensor, manifest
├── reports/                  # hasil kecil yang di-commit: figures/, results/*.json, tabel
├── docs/                     # PLAN.md, AI_Usage_Log.md
├── data/                     # (diabaikan Git) raw/DAiSEE, processed/cache
├── models/                   # (diabaikan Git) checkpoint
├── requirements.txt
└── README.md
```

## 2. Data preparation & EDA

**Manifest**
- Sumber label: CSV per split. Train dan Validation boleh fallback ke `AllLabels.csv` (124 dan 291 klip). Test hanya memakai label resmi.
- 82 video Test tanpa label dibuang.
- Satu entri Train tidak punya video dan dicatat.
- Cek tidak ada peserta yang muncul di dua split.

**Preprocessing**
1. Ambil 16 frame yang tersebar merata dalam klip 10 detik (sekitar 300 frame).
2. Deteksi wajah dengan **MediaPipe BlazeFace**, detektor yang sama dengan aplikasi supaya train dan deploy konsisten. Ambil wajah terbesar dan crop dengan margin 20%.
3. Resize ke 112 × 112 RGB, lalu simpan sebagai cache `.npz` uint8 beserta mask frame terdeteksi.
4. Klip dengan kurang dari 8 wajah terdeteksi dibuang dan dicatat. Frame yang wajahnya tidak terdeteksi diisi crop terdekat.
5. Normalisasi:
   - mean/std ImageNet untuk model pretrained;
   - statistik Train untuk baseline.
6. Augmentasi, hanya di Train dan dengan parameter yang sama untuk semua frame dalam satu klip:
   - horizontal flip;
   - brightness/contrast jitter, untuk variasi pencahayaan;
   - rotasi atau affine kecil, untuk sudut wajah;
   - random erasing ringan.

**Isi EDA** (gambar disimpan di `reports/figures/`)
- Sumber dan lisensi DAiSEE.
- Jumlah klip per split, distribusi 3 kelas, dan distribusi 4 afek asli.
- Distribusi kelas per peserta: apakah kelas Terdistraksi hanya datang dari sedikit orang?
- Gender dari folder `GenderClips/`: distribusi kelas per gender.
- Kualitas data:
  - tingkat deteksi wajah per klip;
  - histogram kecerahan crop;
  - ukuran wajah;
  - perkiraan sudut kepala.
- Bias dan keterbatasan:
  - imbalance kira-kira 17:1;
  - label subjektif dari crowd annotator;
  - satu label untuk 10 detik penuh;
  - populasi dan setting rekaman yang sempit;
  - pencahayaan dan sudut kamera.

## 3. Eksperimen terstruktur

Setiap skenario hanya mengubah **satu variabel** dibanding skenario sebelumnya.

| ID | Model | Variabel yang diubah | Alasan |
|---|---|---|---|
| **B0** | CNN kecil dari nol, rata-rata embedding 16 frame, CE tanpa bobot, tanpa augmentasi | — | Titik pembanding |
| **E1** | MobileNetV3-Small pretrained ImageNet, 2 blok terakhir di-fine-tune, rata-rata temporal | Transfer learning | Data wajah sedikit, jadi fitur pretrained seharusnya lebih kuat |
| **E2** | E1 + GRU 1 layer di atas urutan embedding | Pemodelan temporal | Kebosanan dan distraksi berupa perilaku dalam waktu, bukan satu frame |
| **E3** | E2 + class-weighted CE + augmentasi | Penanganan imbalance | Kelas Terdistraksi hanya 248 klip di Train |
| E4 (opsional) | E3 dengan EfficientNet-B0 | Arsitektur backbone | Trade-off akurasi vs FPS |

**Setting tetap**
- AdamW;
- LR 1e-3 untuk head, 1e-4 untuk backbone;
- batch 16 klip;
- maksimal 25 epoch, early stopping pada macro-F1 Validation (patience 5);
- seed 42.

Model terbaik dipilih dari Validation. **Test hanya dijalankan sekali**, untuk model-model final.

## 4. Evaluasi, error analysis, dan real-world suitability

**Metrik**
- Accuracy, per-class Precision/Recall/F1, macro-F1, dan confusion matrix.
- Baseline trivial "selalu Fokus" sebagai pembanding.

**Training analysis**
- Kurva train vs val untuk loss dan macro-F1 per epoch, dari `history.json`.
- Interpretasi: overfitting, underfitting, konvergensi, dan dampak imbalance.

**Tabel perbandingan**
- macro-F1, accuracy, training time, jumlah parameter, ukuran file (MB);
- waktu inferensi per klip di CPU laptop;
- FPS end-to-end (deteksi + model) di laptop tanpa GPU.

**Error analysis**
- Setiap klip Test yang salah prediksi diberi atribut otomatis:
  - kecerahan;
  - tingkat deteksi wajah;
  - ukuran wajah;
  - sudut kepala;
  - gender.
- Bandingkan tingkat error per kelompok, lalu tampilkan grid contoh frame dari pola yang muncul.

**Robustness**
- Evaluasi ulang Test dengan gambar digelapkan, di-blur, dan sedikit dirotasi, lalu catat penurunan macro-F1.

**Real-world suitability**
- Apakah model dengan macro-F1 tertinggi juga layak real-time di laptop biasa?
- Apa dampak jendela 16 frame terhadap latensi status?
- Apa batas etis: hasilnya estimasi pola visual, bukan penilaian mahasiswa.

## 5. Aplikasi dan demo

- **Streamlit + streamlit-webrtc.**
  - Mode **Webcam**: BlazeFace mendeteksi wajah, tracker sederhana memberi ID, buffer 16 crop per wajah, lalu model menampilkan status Fokus/Bosan/Terdistraksi beserta probabilitasnya. Status diperbarui setiap beberapa detik.
  - Mode **Upload video**: hasilnya timeline status per wajah.
- **Video demo 1 menit:** masalah → webcam live → hasil → keterbatasan.
- **Slide 10 menit:** latar belakang, dataset, model, eksperimen, evaluasi, demo, refleksi.

## 6. Checklist & titik commit

Setiap **💾 Commit** menandai saat yang aman untuk commit: tes lulus dan hasilnya bisa diperiksa.

**Fase 0: Reset**
- [x] Bersihkan proyek lama dan buat branch `v2`
- [x] Tulis rencana (`docs/PLAN.md`)
- 💾 **Commit 1:** `Reset project for v2 and add plan`

**Fase 1: Scaffold & manifest**
- [x] `labels.py` (pemetaan A) dan `manifest.py`
- [x] `pyproject.toml`, `.gitignore`
- [x] venv dan `requirements.txt` dengan versi yang di-pin
- [x] Tes lulus
- [x] Manifest DAiSEE asli dibangun dan angkanya cocok dengan tabel di atas
- [x] README awal (setup + cara menjalankan)
- [x] `models.py`, `dataset.py`, `train.py`, `preprocess.py` beserta tesnya
- [x] Panduan GPU (`docs/GPU_Guide.md`)
- 💾 **Commit 2:** `Add scaffold, label mapping and manifest`

**Fase 2: Preprocessing & EDA**
- [x] `preprocess.py`: 16 frame, BlazeFace, crop 112×112, cache `.npz`
- [x] Pilot cache pada beberapa klip dan cek visual hasil crop (36/36 klip ok, sekitar 1 klip/detik dengan 10 worker)
- [x] Cache penuh untuk semua split (8.985/8.985 ok, 15 menit)
- [x] `notebooks/01_eda.ipynb` dan figur di `reports/figures/`
- 💾 **Commit 3:** `Add preprocessing and EDA`

**Fase 3: Model & training**
- [x] `dataset.py` (normalisasi + augmentasi) dan `models.py` (B0, E1, E2)
- [x] `train.py` yang menyimpan `history.json` dan checkpoint terbaik
- [x] Uji kecil di CPU: loss turun pada subset kecil (B0 dan E3, lihat `docs/Run_Log.md`)
- 💾 **Commit 4:** `Add models and training loop`
- [ ] Kirim paket GPU ke teman (lihat `docs/GPU_Guide.md`)
- [ ] Training penuh B0, E1, E2, E3 di RTX 3060
- [ ] Salin `history.json` dan `config.json` tiap run ke `reports/results/`
- 💾 **Commit 5:** `Add training results for B0-E3`

**Fase 4: Evaluasi & analisis**
- [x] `evaluate.py`: metrik, confusion matrix, kurva per epoch (diuji pada checkpoint smoke)
- [x] `benchmark.py`: params, ukuran, waktu inferensi, FPS (diuji pada checkpoint smoke)
- [x] Kode error analysis + robustness
- [ ] Jalankan evaluate + benchmark pada model hasil GPU
- [ ] Pilih model final untuk aplikasi
- 💾 **Commit 6:** `Add evaluation, benchmark and error analysis`

**Fase 5: Aplikasi & demo**
- [x] `inference.py` dan `app/streamlit_app.py` (webcam + upload video; upload sudah diuji)
- [ ] Tes webcam di laptop dan catat FPS
- 💾 **Commit 7:** `Add Streamlit app`
- [ ] Rekam video demo 1 menit
- [ ] Slide presentasi 10 menit
- [ ] README final dan `docs/AI_Usage_Log.md`
- 💾 **Commit 8:** `Finalize docs for session 13`

**Menyusul:** laporan, user testing.
