# Analisis kesalahan MobileNetV3 M2 pada DAiSEE

M2 epoch 9 memperoleh **macro-F1 0,2394** dan **akurasi 46,22%** pada 1.733 klip Test. Penyebab langsung rendahnya macro-F1 terlihat pada distribusi prediksi. Model terlalu sering memilih **High**, hampir selalu melewatkan **Low**, dan gagal mengenali semua contoh **Very Low** yang tersedia. Analisis ini memakai checkpoint yang sudah dipilih dari Validation dan prediksi ulang yang menghasilkan confusion matrix identik dengan evaluasi awal.

## Pola kesalahan yang terukur

| Kelas aktual | Prediksi 0 | Prediksi 1 | Prediksi 2 | Prediksi 3 | Recall |
|---|---:|---:|---:|---:|---:|
| 0 · Very Low | 0 | 0 | 4 | 0 | 0,00% |
| 1 · Low | 0 | 2 | 63 | 11 | 2,63% |
| 2 · High | 57 | 13 | 597 | 196 | 69,18% |
| 3 · Very High | 53 | 21 | 514 | 202 | 25,57% |

- **Prediksi menumpuk pada kelas High.** Kelas ini mencakup 863 klip aktual (49,8%) dan menerima 1.178 prediksi (68,0%). Sebanyak 581 dari 932 kesalahan berakhir di kelas High.
- **High dan Very High sulit dipisahkan.** Sebanyak 514 klip Very High diprediksi High dan 196 klip High diprediksi Very High. Kedua arah mencakup 710 dari 932 kesalahan (76,2%).
- **Skor keluaran tinggi masih dapat menyertai prediksi salah.** Ada 33 kesalahan dengan skor softmax tertinggi minimal 0,80. Skor tersebut belum melalui uji kalibrasi.

## Faktor yang didukung data

### Kelas bawah sangat jarang di Train

Train berisi 34 klip Very Low (0,63%) dan 207 klip Low (3,81%) dari 5.434 klip. Pada Validation, pembobotan M2 meningkatkan recall Low dari 12/157 pada M1 menjadi 22/157, tetapi recall Very Low tetap 0/19. Recall Very High juga turun dari 58,46% ke 42,39%. Pembobotan mengubah penalti klasifikasi dan hasilnya menunjukkan pertukaran performa antar kelas. Bukti ini berasal dari satu seed. Test hanya punya empat contoh Very Low, sehingga recall 0/4 harus dibaca bersama ukuran sampelnya.

### Peningkatan di Train lebih besar daripada di Validation

Dari epoch 1 ke epoch 9, macro-F1 Train M2 naik dari 0,307 ke 0,466, sedangkan Validation naik dari 0,248 ke 0,299 dan sempat turun ke 0,229 pada epoch 5. Test menghasilkan 0,239 pada peserta yang terpisah. Selisih dan fluktuasi ini konsisten dengan generalisasi yang terbatas. Kurva ini tidak mengisolasi overfitting dari perbedaan distribusi peserta atau variasi proses optimisasi.

### Deteksi wajah membatasi cakupan tetapi bukan pola utama kesalahan

Preprocessing menolak 51 dari 1.784 klip Test berlabel (2,86%), termasuk 8 dari 84 klip Low (9,52%). Evaluasi mencakup klip yang berhasil diproses. Di antara klip tersebut, 875 dari 932 kesalahan terjadi meskipun wajah terdeteksi pada seluruh 16 frame. Itu sekitar 93,9% kesalahan, sejalan dengan besarnya proporsi klip yang memiliki 16 deteksi (93,2%).

| Frame dengan deteksi | Klip | Akurasi |
|---|---:|---:|
| 8–12 | 35 | 48,6% |
| 13–15 | 82 | 52,4% |
| 16 | 1.616 | 45,9% |

Kelompok kecil ini memiliki komposisi kelas yang berbeda, dan jumlah deteksi tidak mengukur ketepatan posisi crop. Pola di atas tidak mendukung kesimpulan bahwa sedikitnya frame terdeteksi adalah pendorong utama kesalahan pada klip yang sudah lolos.

## Dugaan yang masih perlu diuji

- **Cahaya dan blur.** Akurasi kuartil crop paling gelap 54,0% dan kuartil paling terang 53,2%. Untuk ketajaman berdasarkan varians Laplacian, kuartil terbawah 49,9% dan kuartil teratas 37,8%. Ini perbandingan antar klip, dengan komposisi kelas, peserta, dan isi frame yang berbeda. Nilai Laplacian juga dipengaruhi tekstur. Uji perubahan terang dan blur pada klip yang sama dapat mengukur sensitivitas model secara lebih langsung.
- **Konteks gambar dan urutan waktu.** Model hanya menerima crop wajah dari 16 frame, lalu merata-ratakan embedding sebelum klasifikasi. Pengacakan urutan frame mempertahankan rata-rata fitur, sehingga model tidak membedakan urutan kejadian. Crop juga mengurangi konteks di luar wajah. Besarnya dampak kedua pilihan ini belum diukur. Perbandingan crop dengan full frame atau agregasi temporal perlu memakai protokol Train/Validation yang sama.
- **Ambiguitas label berdekatan.** Kesalahan High ↔ Very High konsisten dengan dugaan bahwa dua tingkat yang berdekatan berbagi ciri visual. Matriks kesalahan saja tidak membuktikan label keliru atau anotator tidak sepakat. Pemeriksaan manual pada contoh terpilih dan data kesepakatan anotator, jika tersedia, dapat menguji dugaan ini.

## Kesimpulan untuk laporan proyek

Keterbatasan utama adalah pemisahan kelas High dari Very High serta recall yang rendah pada dua kelas terbawah. Ketimpangan Train adalah faktor yang terukur, sedangkan pengaruh cahaya, blur, kualitas crop, dan pilihan agregasi masih memerlukan uji terkontrol. Gunakan Validation untuk eksperimen lanjutan agar hasil Test yang sudah dibuka tidak menjadi dasar penyetelan model.

## Bukti lokal

- Evaluasi dan audit kelas tersedia di `data/processed/evaluation/m2-epoch9-test.json`.
- Prediksi dan pengukuran crop per klip tersedia di `data/processed/evaluation/m2-epoch9-test-error-analysis.csv`.
- Riwayat training dan Validation tersedia di `data/processed/runs/mobilenet-full-20261206/`.

## Protokol perbaikan M3

M3 mempertahankan arsitektur, fine-tuning parsial, dan cross-entropy M1. Setiap klip Train mendapat bobot sampling `1 / sqrt(jumlah klip kelas)`. Pengambilan ulang terbatas pada Train dengan 5.434 draw per epoch. Cara ini menambah paparan kelas langka tanpa mengubah komposisi Validation atau menggabungkan oversampling dengan loss berbobot.

Untuk perbandingan awal, gunakan cache yang sama, 10 epoch, batch size 4, dan seed 42. Pilih checkpoint M3 berdasarkan macro-F1 Validation. Terhadap M2, M3 harus menaikkan macro-F1, benar pada setidaknya satu klip Very Low, mempertahankan recall Low, dan membatasi penurunan recall High dan Very High masing-masing maksimal lima poin persentase. Seluruh syarat harus terpenuhi sebelum mengganti checkpoint. Satu prediksi Very Low yang benar berfungsi sebagai alarm minimal untuk recall nol dan masih perlu dikonfirmasi dengan bukti lebih luas.

Skrip `scripts/check_validation_candidate.py` memeriksa cakupan kelas dan anggaran epoch. Simpan confusion matrix, recall per kelas, distribusi prediksi, serta jumlah pengambilan klip Train per kelas. Jika kriteria gagal, pertahankan M2 dan catat trade-off sebelum merancang eksperimen berikutnya. Test yang sudah dibuka tetap menjadi hasil evaluasi M2.

Jalankan dari root FocusLens. Gunakan path baru pada `$run` dan `--output` jika mengulang.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
$cache = 'data/processed/frame_cache/f40f993aef2e6c1d'
$run = 'data/processed/runs/M3-full-cpu-seed42'
$python = '.\focuslens-venv\Scripts\python.exe'
& $python -u scripts/train_mobilenet.py --experiment M3 --cache $cache --output $run --device cpu --batch-size 4 --epochs 10 --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Training M3 gagal.' }
& $python scripts/check_validation_candidate.py --reference data/processed/runs/mobilenet-full-20261206/M2-full/history.json --candidate "$run/history.json" --output data/processed/evaluation/m3-validation-gate.json
```

## Hasil eksperimen M3

M3 menyelesaikan 10 epoch di CPU, dengan total waktu loop 28 menit 36 detik. Checkpoint terbaik berasal dari epoch 2. Pada epoch tersebut, jumlah pengambilan klip Train dari kelas 0 dan 1 adalah 278 dan 638, termasuk pengulangan klip. Keduanya meningkat dibanding 34 dan 207 klip dalam satu lintasan Train tanpa oversampling.

| Metrik Validation | M2 epoch 9 | M3 epoch 2 | Pemeriksaan |
|---|---:|---:|---|
| Macro-F1 | 0,2993 | 0,3002 | Lulus peningkatan minimum |
| Akurasi | 50,06% | 48,18% | Metrik pendamping |
| Recall Very Low | 0/19 (0,00%) | 0/19 (0,00%) | Gagal |
| Recall Low | 22/157 (14,01%) | 27/157 (17,20%) | Lulus |
| Recall High | 557/891 (62,51%) | 477/891 (53,54%) | Gagal, turun 8,98 poin persentase |
| Recall Very High | 248/585 (42,39%) | 292/585 (49,91%) | Lulus |

M3 mengurangi jumlah prediksi High dari 1.000 menjadi 815 pada 1.652 klip Validation. M3 membuat 21 prediksi Very Low dan tidak satu pun benar. Macro-F1 Train M3 naik dari 0,481 pada epoch 2 ke 0,672 pada epoch 10, sementara macro-F1 Validation turun dari 0,300 ke 0,246. Paparan berulang membantu model mempelajari klip Train tetapi belum memperbaiki generalisasi secara konsisten.

**Keputusan.** Pertahankan checkpoint M2 epoch 9. M3 gagal pada dua dari lima pemeriksaan, dan kenaikan macro-F1 sebesar 0,0009 dari satu seed terlalu kecil untuk menyimpulkan perbaikan yang stabil. M3 dijalankan di CPU, sementara M2 dilatih di GPU. Hasil ini membandingkan kandidat pada Validation yang sama dan belum mengisolasi efek perangkat. Test tidak dijalankan ulang.

Kedua checkpoint M3 berhasil dimuat dan menghasilkan empat logit finite di CPU. Tiga tes otomatis lulus, termasuk kasus ketika macro-F1 membaik tetapi recall Very Low tetap nol. Riwayat dan checkpoint tersimpan di `data/processed/runs/M3-full-cpu-seed42/`. Keputusan otomatis tersimpan di `data/processed/evaluation/m3-validation-gate.json`.

## Protokol perbaikan M4

M4 mengganti rata-rata embedding M2 dengan GRU satu arah yang mempunyai 64 unit tersembunyi. GRU menerima 16 embedding MobileNetV3 sesuai urutan frame dan classifier memetakan state terakhir ke empat kelas. Cache, dua blok backbone yang dilatih, learning rate, loss berbobot, batch size 4, seed 42, dan anggaran 10 epoch mengikuti M2.

Bandingkan checkpoint dengan macro-F1 Validation terbaik menggunakan lima kriteria yang sama dengan M3. Ukur juga jumlah kekeliruan High ↔ Very High. Evaluasi pembanding dengan urutan frame dibalik hanya pada Validation untuk menguji sensitivitas checkpoint M4 terhadap urutan. Perbandingan M2–M4 mencakup perubahan urutan dan kapasitas head. Uji pembalikan menunjukkan sensitivitas terhadap urutan pada checkpoint yang sama.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$cache = 'data/processed/frame_cache/f40f993aef2e6c1d'
$run = 'data/processed/runs/M4-gru-cpu-seed42'
$python = '.\focuslens-venv\Scripts\python.exe'
& $python -u scripts/train_mobilenet.py --experiment M4 --cache $cache --output $run --device cpu --batch-size 4 --epochs 10 --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Training M4 gagal.' }
& $python scripts/check_validation_candidate.py --reference data/processed/runs/mobilenet-full-20261206/M2-full/history.json --candidate "$run/history.json" --output data/processed/evaluation/m4-validation-gate.json
```

## Hasil eksperimen M4

M4 menyelesaikan 10 epoch di CPU dengan waktu loop Train dan Validation sekitar 55 menit 11 detik. Checkpoint terbaik berasal dari epoch 6. M2 dan M4 memakai masing-masing 5.434 klip Train dan 1.652 klip Validation per epoch.

| Metrik Validation | M2 epoch 9 | M4 epoch 6 |
|---|---:|---:|
| Macro-F1 | 0,2993 | 0,2778 |
| Akurasi | 50,06% | 47,22% |
| Recall Very Low | 0/19 (0,00%) | 0/19 (0,00%) |
| Recall Low | 22/157 (14,01%) | 13/157 (8,28%) |
| Recall High | 557/891 (62,51%) | 449/891 (50,39%) |
| Recall Very High | 248/585 (42,39%) | 318/585 (54,36%) |
| Kesalahan High ↔ Very High | 597 | 604 |

M4 mengenali 70 klip Very High lebih banyak dan 108 klip High lebih sedikit. Pergeseran prediksi ini tidak mengurangi total kebingungan antara dua kelas tersebut. M4 gagal empat dari lima kriteria penerimaan. M2 epoch 9 tetap terpilih, dan split Test tidak digunakan untuk eksperimen ini.

Membalik urutan frame pada checkpoint M4 yang sama mengubah prediksi **276 dari 1.652 klip** (16,7%) dan menurunkan macro-F1 Validation dari 0,2778 ke 0,2700. Confusion matrix pada urutan asli cocok persis dengan history. GRU peka terhadap urutan frame, sementara manfaat urutan asli pada konfigurasi ini belum mengimbangi penurunan dari M2. Hasil ini terbatas pada satu seed. M4 dilatih di CPU dan M2 di GPU, sehingga efek perangkat belum diisolasi.

Kedua checkpoint M4 berhasil dimuat ulang untuk inferensi CPU. Riwayat dan checkpoint berada di `data/processed/runs/M4-gru-cpu-seed42/`. Pemeriksaan penerimaan dan uji urutan berada di `data/processed/evaluation/m4-validation-gate.json` dan `data/processed/evaluation/m4-validation-frame-order.json`.

## Tinjauan visual crop pada Validation

Periksa dua posisi waktu yang sama pada frame asli dan crop cache untuk 12 klip dari 12 peserta berbeda. Pemilihan memakai seed 42 dengan tiga klip per kelompok High → Very High, Very High → High, High yang benar, dan Very High yang benar. Kedua frame yang ditinjau memiliki deteksi wajah langsung. Prediksi ulang M2 epoch 9 di CPU memakai 1.652 klip, dengan satu perbedaan hitungan High → Very High dibanding confusion matrix GPU. Pemilihan contoh memakai prediksi CPU.

- Crop umumnya mempertahankan mata, mulut, arah kepala, dan ekspresi, sekaligus memotong bahu dan bagian atas tubuh. Frame penuh di beberapa contoh memperlihatkan letak tubuh dan jarak relatif dari kamera. Pada satu contoh High yang benar, posisi lengan dan tangan di sekitar dagu lebih jelas pada frame penuh. Dua frame per klip tidak cukup untuk menilai semua gerakan sepanjang video.
- Pada enam contoh yang tertukar, dua posisi waktu umumnya terlihat serupa dan konteks tambahan sering berupa dinding, kursi, atau ruang. Contoh yang diprediksi benar juga kehilangan konteks saat di-crop. Tidak terlihat pola postur atau gerakan yang secara konsisten membedakan kedua kelas pada sampel ini.
- Crop memperbesar detail pada wajah yang kecil di frame penuh. Jika semua frame 640 × 480 diperkecil menjadi input 112 × 112, wajah akan menempati lebih sedikit piksel dan porsi latar akan bertambah. Crop diperluas ke kepala dan bahu menjadi kandidat yang lebih langsung untuk menguji manfaat konteks dengan resolusi input yang sama.

Untuk eksperimen lanjutan, bandingkan crop wajah M2, crop kepala-bahu, dan full frame bila anggaran memungkinkan. Gunakan 16 indeks frame, klip yang sama per split, arsitektur M2, dan kriteria Validation yang sama. Dengan demikian, perubahan cakupan klip tidak ikut menjelaskan perubahan skor. Pemeriksaan visual ini hanya mendukung pengujian hipotesis. Pengaruh crop terhadap macro-F1 belum diukur. Panel dan daftar sampel tersimpan lokal di `data/processed/evaluation/m2-validation-visual-review/`.

## Uji area mata pada Validation

Pipeline mendeteksi lokasi wajah dengan Haar Cascade. MobileNetV3-Small dengan bobot awal ImageNet mengekstrak fitur dari setiap crop wajah. M2 melatih dua blok fitur terakhir dan classifier empat kelas pada DAiSEE. Deteksi wajah memberikan kotak crop, sementara classifier belajar dari seluruh area crop untuk memprediksi label klip. [MobileNetV3](https://arxiv.org/abs/1905.02244) · [Bobot TorchVision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

Uji inferensi memakai checkpoint M2 epoch 9 dan seluruh 1.652 klip Validation. Pada semua 16 frame setiap klip, filter rata-rata 19 × 19 diterapkan hanya pada pita perkiraan area mata atau pita wajah bawah dengan luas yang sama (27 × 78 piksel). Pita ditentukan dari koordinat crop 112 × 112 dan tidak dilacak per wajah. Split Test tidak digunakan.

| Kondisi | Macro-F1 | Akurasi | Prediksi berbeda dari crop asli |
|---|---:|---:|---:|
| Crop asli | 0,2990 | 50,00% | 0 |
| Pita sekitar mata diburamkan | 0,2898 | 45,40% | 401 |
| Pita wajah bawah diburamkan | 0,2903 | 45,28% | 613 |

Kedua perlakuan menurunkan macro-F1 sebesar sekitar 0,009. Pita mata juga dapat mencakup alis, bingkai kacamata, dan bagian hidung. Hasil menunjukkan bahwa gangguan pada kedua area memengaruhi prediksi, dengan penurunan macro-F1 yang serupa. Efek spesifik pupil, gerak mata, kedipan, atau landmark belum diisolasi. Bukti ada di `data/processed/evaluation/m2-validation-eye-band-ablation.json`.

Percobaan berikutnya dapat memakai MediaPipe Face Landmarker pretrained untuk memperoleh posisi landmark per frame, lalu menambahkan ringkasan keterbukaan mata dan kualitas deteksi ke embedding M2. Ukur cakupan landmark per kelas dan pertahankan semua klip Validation dengan mask untuk landmark yang hilang. Bandingkan dengan M2 pada cache dan kriteria yang sama. Estimasi jumlah kedipan memerlukan sampling lebih rapat daripada 16 frame yang tersebar pada satu klip. [Dokumentasi MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)

## Protokol perbaikan M5

M5 memakai RGB, checkpoint awal ImageNet, dan loss berbobot seperti M2. MediaPipe Face Landmarker menganalisis frame cache dengan deteksi wajah langsung. Untuk setiap klip, M5 merangkum rasio bukaan kelopak kiri dan kanan serta dua komponen orientasi kepala. Fitur terdiri dari rata-rata dan simpangan baku empat sinyal, ditambah proporsi frame dengan landmark. Statistik normalisasi dihitung dari Train. Klip dengan landmark hilang tetap dipakai. Kanal landmark memberi kontribusi nol saat tidak ada landmark yang valid dan bobotnya diinisialisasi nol agar prediksi awal berasal dari jalur RGB.

Gunakan 10 epoch, batch size 4, dan seed 42. Bandingkan checkpoint terbaik M5 dan M2 pada Validation lengkap. Selain kriteria penerimaan sebelumnya, jumlah kesalahan High ↔ Very High harus turun. Laporkan precision serta recall kelas langka, dan ukur prediksi saat kanal landmark dimatikan pada checkpoint M5 yang sama. Hindari penyetelan pada Test.

```powershell
$python = '.\focuslens-venv\Scripts\python.exe'
$cache = 'data/processed/frame_cache/f40f993aef2e6c1d'
$features = 'data/processed/evaluation/m5-landmark-features.json'
$run = 'data/processed/runs/M5-landmarks-cpu-seed42'
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python -u scripts/build_landmark_features.py --cache $cache --asset data/processed/models/face_landmarker.task --output $features --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Ekstraksi landmark gagal.' }
& $python -u scripts/train_mobilenet.py --experiment M5 --cache $cache --landmark-features $features --output $run --device cpu --batch-size 4 --epochs 10 --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Training M5 gagal.' }
& $python scripts/check_validation_candidate.py --reference data/processed/runs/mobilenet-full-20261206/M2-full/history.json --candidate "$run/history.json" --output data/processed/evaluation/m5-validation-gate.json --require-fewer-high-confusions
```

Ekstraksi memakai [aset Face Landmarker float16 v1 resmi](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). Simpan aset di `data/processed/models/face_landmarker.task`. Gunakan path output baru untuk pengulangan yang perlu disimpan.

## Hasil eksperimen M5

Ekstraksi MediaPipe 1.2.3 selesai dalam 439 detik. Semua 5.434 klip Train dan 1.646 dari 1.652 klip Validation memiliki setidaknya satu frame dengan landmark valid. Enam klip Validation tanpa landmark (tiga High dan tiga Very High) tetap dinilai melalui jalur RGB. M5 selesai dilatih 10 epoch di CPU. Checkpoint terbaik berasal dari epoch 6.

| Metrik Validation | M2 epoch 9 | M5 epoch 6 |
|---|---:|---:|
| Macro-F1 | 0,2993 | 0,3039 |
| Akurasi | 50,06% | 47,52% |
| Recall Very Low | 0/19 (0,00%) | 1/19 (5,26%) |
| Recall Low | 22/157 (14,01%) | 21/157 (13,38%) |
| Recall High | 557/891 (62,51%) | 465/891 (52,19%) |
| Recall Very High | 248/585 (42,39%) | 298/585 (50,94%) |
| Kesalahan High ↔ Very High | 597 | 567 |

M5 memenuhi dua sasaran eksplorasi, yaitu macro-F1 naik 0,0046 dan kesalahan High ↔ Very High turun 30 klip. Kedua arah berubah berbeda. Very High → High turun dari 318 ke 217, sementara High → Very High naik dari 279 ke 350. Precision Very Low adalah 1/13 (7,69%). Precision Low turun dari 22/98 (22,45%) ke 21/165 (12,73%).

| Masukan checkpoint M5 pada Validation | Macro-F1 | Kesalahan High ↔ Very High |
|---|---:|---:|
| Semua fitur | 0,3039 | 567 |
| Fitur mata dinetralkan | 0,2827 | 615 |
| Fitur orientasi kepala dinetralkan | 0,2942 | 588 |
| Seluruh fitur landmark dimatikan | 0,2821 | 616 |

Uji ini menonaktifkan fitur saat inferensi pada checkpoint yang sama. Dukungan fitur mata terhadap M5 terlihat dalam konfigurasi ini. Pengaruhnya pada model yang dilatih ulang tanpa fitur mata dan konsistensi lintas seed belum diuji. Precision serta recall menunjukkan bahwa kenaikan macro-F1 masih disertai trade-off besar.

**Keputusan.** Pertahankan M2. M5 lulus empat dari enam pemeriksaan, dengan kegagalan pada recall Low dan penurunan recall High sebesar 10,33 poin persentase. Perbandingan memakai satu seed, M5 di CPU dan M2 di GPU. Test tidak digunakan. Kedua checkpoint M5 berhasil dimuat kembali dan confusion matrix checkpoint terbaik cocok dengan log.

Artefak lokal berada di `data/processed/runs/M5-landmarks-cpu-seed42/` serta `data/processed/evaluation/m5-validation-gate.json`, `m5-validation-landmark-ablation.json`, dan `m5-landmark-features.json`. Uji kontribusi dapat diulang dengan `python -m scripts.check_landmark_contribution --help`.
