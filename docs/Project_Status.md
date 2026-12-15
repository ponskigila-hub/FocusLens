# Status FocusLens

Untuk alur aktif dan hasil Test klasifikasi Low/High, lihat [README](../README.md) dan [Evaluasi Biner](Binary_Evaluation.md). Catatan berikut merekam pengembangan dan pengujian sebelumnya.

## 1 Desember 2026

Tahap aktif adalah Phase 3 — Deep Learning. Phase 2 telah menghasilkan pipeline yang teruji pada subset. Cache dataset penuh masih tertunda. Lingkungan CPU lokal memakai Python 3.11.9 dan PyTorch 2.15.0+cpu. Training penuh direncanakan di perangkat GPU anggota tim.

## Keputusan audit

| Keputusan | Alasan |
|---|---|
| Pertahankan split yang ditetapkan folder resmi. Periksa irisan ID peserta dan klip, lalu hentikan penggunaan manifest bila irisan ditemukan. | Pemisahan berdasarkan peserta mencegah klip dari individu yang sama masuk ke split berbeda. |
| Prioritaskan CSV tiap split. Izinkan fallback ke `AllLabels.csv` pada Train dan Validation, dengan sumber label tercatat per baris. | Memanfaatkan klip berlabel yang tersedia sambil mempertahankan jejak asal label. |
| Gunakan label resmi Test saja. | Menjaga definisi evaluasi Test sesuai CSV split. |
| Catat status video atau label hilang, serta label invalid atau konflik. | Setiap pengecualian bisa ditelusuri dan diputuskan sebelum training. |
| Simpan path relatif terhadap root dataset dan urutkan baris secara deterministik. | Manifest bisa dipakai ulang setelah dataset dipindahkan ke mesin lain dan keluarannya bisa dibandingkan. |
| Simpan dataset mentah dan hasil turunannya di `data/` yang diabaikan Git. | Menghindari pengunggahan klip, metadata peserta, dan artefak besar. |

`eligible` pada manifest berarti video tersedia dan lolos pemeriksaan label metadata. Validitas decoding dan kualitas visual masih perlu diperiksa.

## Hasil audit metadata

| Split | Video | Peserta | Eligible | CSV split | Fallback | Kelas 0 / 1 / 2 / 3 |
|---|---:|---:|---:|---:|---:|---|
| Train | 5.481 | 70 | 5.481 | 5.357 | 124 | 34 / 214 / 2.649 / 2.584 |
| Validation | 1.720 | 22 | 1.720 | 1.429 | 291 | 23 / 160 / 912 / 625 |
| Test | 1.866 | 21 | 1.784 | 1.784 | 0 | 4 / 84 / 882 / 814 |

Manifest berisi 9.068 baris. Ada 9.067 file video dan satu entri Train yang file videonya hilang, `2100552061.avi`. Sebanyak 82 video Test tidak punya label Engagement di kedua sumber. Tidak ditemukan irisan ID peserta maupun klip antar-split.

## Verifikasi dan kelanjutan

- Audit dijalankan dua kali pada dataset lokal. SHA-256 untuk manifest dan ringkasan identik pada kedua eksekusi.
- Satu tes pytest lulus untuk prioritas label, fallback, konflik, video hilang, dan deteksi irisan.
- SHA-256 berhasil dihitung untuk seluruh 9.067 video. Hasilnya nol file identik dan nol kegagalan baca. Pemeriksaan ini mengukur kesamaan byte. Klip yang di-encode ulang memerlukan pemeriksaan tersendiri.
- Uji CPU memilih tiga klip per kelas di masing-masing split Train dan Validation dengan seed 42. Subset berstrata memberi cakupan semua kelas dengan biaya rendah dan dipakai untuk uji fungsi.
- OpenCV Haar Cascade dipilih sebagai detektor frontal awal karena sudah tersedia dan ringan di CPU. Crop pertama memakai kandidat terbesar, lalu kandidat di frame berikutnya dibatasi menurut posisi crop sebelumnya. Ambang delapan deteksi pada 16 frame adalah parameter pilot.
- Seluruh 384 frame sampel berhasil didekode. Detektor menghasilkan 379 crop. Lima slot terisi dari crop terdekat dalam klip yang sama dan ditandai pada mask `observed` agar bisa ditelusuri.
- Seluruh 24 cache `.npz` berhasil ditulis dan dibaca ulang dengan kesamaan byte array dan mask. Penyimpanan kompresi mempertahankan bentuk `[16, 112, 112, 3]` dan tipe `uint8`. Ringkasan menyimpan versi format, versi library, konfigurasi, dan hash manifest.
- Audit decoding mencatat hasil per klip, FPS, resolusi, estimasi durasi, dan posisi frame gagal di `data/processed/audit/decode.csv`. Frame awal, tengah, dan akhir dipilih untuk mencakup seluruh klip dengan biaya CPU terbatas. Semua 9.067 file tersedia lolos pada tiga posisi dan satu entri tetap berstatus `missing_video`. Kerusakan di frame lain masih mungkin ditemukan saat produksi cache.
- EDA awal membandingkan distribusi kelas, peserta per split, durasi, FPS, resolusi, dan tingkat crop wajah pada pilot. Kelas 0 hanya berisi 34 klip Train dan 4 klip Test. Proporsi crop wajah dilaporkan khusus untuk pilot. Grafik dan ringkasan disimpan di `data/processed/eda/`.
- Notebook `notebooks/focuslens_eda.ipynb` memakai fungsi EDA yang sama dengan CLI agar angka konsisten. Notebook lolos validasi struktur dan semua sel kode dijalankan di virtual environment lokal.
- Cache yang dapat dilanjutkan menyimpan laporan per klip dan memakai fingerprint input audit, kode, detektor, dan versi library. Ukuran file dan waktu modifikasi sumber membatalkan cache per klip saat berubah. File cache dan laporan ditulis lewat penggantian file sementara agar run bisa dilanjutkan setelah interupsi.
- Pilot cache mencakup delapan klip per kelas per split Train/Validation. Semua 64 klip berhasil disimpan dalam 22,61 detik dan seluruhnya dipakai ulang dalam 0,54 detik. Proyeksi linear untuk 7.201 klip Train/Validation sekitar 42 menit di laptop, dengan variasi tergantung isi klip dan I/O. Cache penuh belum dijalankan.
- Baseline Custom CNN mengambil embedding per frame dan meratakannya sebelum klasifikasi empat kelas. Satu langkah optimizer berhasil mengubah bobot. Pilot satu epoch memproses 32 klip Train dan 32 Validation (delapan batch masing-masing) dalam 1,185 detik untuk loop train/validation. Checkpoint smoke dimuat kembali dan menghasilkan empat logit dari satu klip di CPU. Simpan angka pilot sebagai bukti fungsi pipeline.
- Handoff dimulai dari pilot B0 di GPU. E1–E5, resume training, cache penuh, dan evaluasi final masih terbuka.

## 4 Desember 2026 — Hasil pilot GPU

- B0 selesai satu epoch (8 batch Train dan 8 Validation) pada RTX 3060, PyTorch 2.11.0+cu128, CUDA 12.8, dan batch size 4. Loop train/validation membutuhkan 3,944 detik dan total run 7,378 detik. Puncak memori allocator PyTorch adalah 90,3 MiB teralokasi dan 106 MiB direservasi. Angka ini mengukur allocator PyTorch.
- Validation accuracy 25% dan macro-F1 0,10. Seluruh 32 klip Validation diprediksi sebagai kelas 2. Subset seimbang mencakup delapan klip per kelas di masing-masing split dan digunakan sebagai uji fungsi. Evaluasi Test belum dijalankan.
- Angka accuracy dan macro-F1 dihitung ulang dari confusion matrix. `best.pt` cocok dengan konfigurasi dan riwayat log serta berhasil menghasilkan logit finite `[1, 4]` saat dimuat di CPU lokal.
- Enam artefak ZIP disimpan di `data/processed/runs/b0-gpu-pilot-20261204/`. Daftar ID dan provenance subset serta wrapper profil disebut dalam laporan, tetapi tidak disertakan. Minta daftar tersebut bila perlu mereproduksi subset yang sama persis.
- Batch size 4 menjadi konfigurasi awal yang terbukti berjalan pada pilot. Ukur beberapa batch setelah warm-up sebelum mengestimasi durasi training penuh. [Panduan GPU](GPU_Handoff.md)

## Revisi eksperimen — MobileNetV3-Small

- Eksperimen utama beralih ke satu backbone pretrained ImageNet V1 dengan tiga kondisi. M0 membekukan backbone, M1 membuka dua blok fitur terakhir, dan M2 menambahkan loss berbobot pada M1. Ini memungkinkan pengaruh masing-masing perubahan diperiksa dengan data dan arsitektur yang konsisten. Custom CNN B0 menjadi pilot awal dan pembanding opsional.
- Ketiga konfigurasi menerima 16 frame RGB 112 × 112 dari cache, memakai statistik normalisasi ImageNet, dan mengambil rata-rata temporal embedding. Layer beku berada dalam mode evaluasi agar statistik BatchNorm ikut tetap. Classifier memakai learning rate 0,001 dan blok fine-tuning 0,0001.
- Bobot M2 memakai rumus total klip Train dibagi empat kali jumlah klip kelas. Semua konfigurasi memakai cross-entropy tanpa bobot di Validation. Checkpoint dipilih berdasarkan macro-F1 Validation, dengan recall per kelas ikut dicatat.
- Smoke test satu batch Train dan satu batch Validation lulus untuk M0–M2 pada cache pilot CPU. Hasil dan checkpoint berada di `data/processed/runs/mobilenet-M{0,1,2}-cpu-smoke/`. Metrik batch kecil dipakai untuk uji fungsi.
- Verifikasi checkpoint menunjukkan bobot trainable berubah, seluruh state layer beku tetap identik, dan ketiga model menghasilkan empat logit finite di CPU setelah dimuat ulang. Uji tambahan memakai jumlah klip Train per kelas 8/6/4/2. M2 menghasilkan bobot sekitar 0,625/0,833/1,25/2,5 dan training loss berbeda dari M1 pada batch yang sama. Bukti tersimpan di `data/processed/runs/mobilenet-cpu-verification.json`.
- Training penuh M0–M2, resume training, dan evaluasi Test masih terbuka.

## 5 Desember 2026 — Pilot M1 di GPU

- M1 berjalan dua epoch pada RTX 3060, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, dan CUDA 12.8. Batch size 4, 32 klip Train dan 32 Validation, serta delapan batch per split per epoch.
- Loop Train/Validation memerlukan 30,422 detik pada epoch 1 dan 9,417 detik pada epoch 2. Puncak allocator PyTorch sepanjang pilot sebesar 74,388 MiB teralokasi dan 108 MiB direservasi. Angka ini mengukur allocator PyTorch. Durasi pilot belum cukup untuk estimasi training penuh.
- Macro-F1 Train meningkat dari 0,227 ke 0,652, sementara Validation turun dari 0,100 ke 0,094. Checkpoint terbaik berasal dari epoch 1. Hasil Validation pada subset kecil ini bersifat diagnostik dan Test belum dievaluasi.
- Verifikasi lokal mencocokkan SHA-256 checkpoint dan history, menghitung ulang accuracy serta macro-F1 dari confusion matrix, lalu memuat checkpoint di CPU dan menghasilkan empat logit finite dari satu klip cache lokal. Tujuh artefak disimpan di `data/processed/runs/m1-gpu-pilot-20261205/`. Checkpoint epoch kedua dan daftar ID subset tidak disertakan dalam ZIP.
- Berikutnya, bangun cache Train/Validation penuh, audit pengecualian per kelas, lalu ukur throughput pada run yang lebih representatif. Batch size 4 adalah titik awal yang sudah lolos pilot.

## 5 Desember 2026 — Cache penuh Train/Validation

| Split | Kelas Engagement | Klip berlabel | Cache valid | Frame wajah kurang dari 8 |
|---|---|---:|---:|---:|
| Train | 0 · Very Low | 34 | 34 | 0 |
| Train | 1 · Low | 214 | 207 | 7 |
| Train | 2 · High | 2.649 | 2.625 | 24 |
| Train | 3 · Very High | 2.584 | 2.568 | 16 |
| Validation | 0 · Very Low | 23 | 19 | 4 |
| Validation | 1 · Low | 160 | 157 | 3 |
| Validation | 2 · High | 912 | 891 | 21 |
| Validation | 3 · Very High | 625 | 585 | 40 |

- Builder CPU dengan delapan worker menyelesaikan 7.201 klip dalam 25 menit 59,6 detik. Parallelism diterapkan antar-klip dengan detektor terpisah per worker. Semua 64 arsip yang juga tersedia dari pilot identik byte demi byte.
- Audit mencocokkan laporan dengan manifest dan membaca ulang seluruh 7.086 arsip, yang berukuran total sekitar 3,18 GB. Tidak ada masalah verifikasi. Builder memakai ulang seluruh 7.201 hasil saat dijalankan kembali. Split Test berada di luar run ini.
- Seluruh 115 penolakan berasal dari ambang deteksi wajah. Kelas 0 Validation memiliki tingkat penolakan tertinggi, 4 dari 23 (17,4%). Laporkan cakupan preprocessing dan gunakan cache yang sama untuk M0–M2 agar perbandingan konsisten. M2 menghitung bobot dari 5.434 klip Train yang lolos.
- Cache berada di `data/processed/frame_cache/f40f993aef2e6c1d/` dan ringkasan audit di `data/processed/audit/frame_cache.json`. Berikutnya, profilkan M1 pada RTX 3060 dengan cache penuh untuk menetapkan batch size dan anggaran epoch. [Panduan GPU](GPU_Handoff.md)

## 6 Desember 2026 — Profil M1 dari cache penuh

- RTX 3060 dengan batch size 4 memproses 100 batch Train dan 100 batch Validation per epoch. Waktu loop 20,232 detik pada epoch 1 dan 7,597 detik pada epoch 2. Puncak memori allocator PyTorch 74,388 MiB teralokasi dan 110 MiB direservasi.
- Epoch 2 terpilih dengan macro-F1 Validation 0,236 dan accuracy 49,5%. Recall kelas 0 dan 1 sama-sama nol. Validation profil hanya memakai 400 klip pertama sesuai urutan cache, sehingga metrik ini terbatas pada diagnosis. Test belum dievaluasi.
- Semua konfigurasi direkomendasikan mulai dari batch size 4, seed 42, dan 10 epoch sebagai anggaran awal yang sama. Hapus batas batch dan ukur durasi epoch penuh. Estimasi linear kasar dari profil sekitar 67 detik per epoch M1, dengan campuran batch Train/Validation berbeda sehingga waktu aktual perlu dicatat.
- Bukti run berada di `data/processed/runs/m1-gpu-profile-20261206/`. Daftar dan ringkasan cache GPU dicocokkan dengan audit lokal. History, checkpoint, dan inferensi CPU diverifikasi. [Panduan GPU](GPU_Handoff.md)

## 7 Desember 2026 — Verifikasi training penuh

RTX 3060 menjalankan M0–M2 pada 6 Desember, masing-masing 10 epoch dengan batch size 4 dan seed 42. Setiap epoch memakai 5.434 klip Train dan 1.652 Validation dari cache yang sama. Total waktu sesi sekitar 35 menit 41 detik.

| Eksperimen | Epoch terbaik | Macro-F1 Validation | Akurasi Validation | Recall kelas 0 / 1 / 2 / 3 |
|---|---:|---:|---:|---|
| M0 | 9 | 0,2687 | 50,91% | 0,00% / 0,00% / 50,17% / 67,35% |
| M1 | 8 | 0,2849 | 48,79% | 0,00% / 7,64% / 50,73% / 58,46% |
| M2 | 9 | 0,2993 | 50,06% | 0,00% / 14,01% / 62,51% / 42,39% |

M2 epoch 9 terpilih berdasarkan macro-F1 Validation. Dibanding M1, M2 menaikkan recall kelas 1 dari 12/157 ke 22/157 dan menurunkan recall kelas 3. Ketiganya gagal mengenali 19 klip Validation kelas 0. Kesimpulan perbandingan ini berasal dari satu seed.

Hash sembilan file utama dicocokkan, metrik dihitung ulang dari confusion matrix untuk 30 epoch, dan keenam checkpoint menghasilkan empat logit finite pada inferensi CPU. Artefak tersimpan di `data/processed/runs/mobilenet-full-20261206/`. Test belum dijalankan. Evaluasi Test berikutnya memakai checkpoint M2 epoch 9 dan mencatat ukuran sampel serta pengecualian preprocessing.

## 7 Desember 2026 — Evaluasi Test M2

Evaluasi memakai checkpoint M2 epoch 9 yang sudah dipilih melalui Validation. Fingerprint preprocessing cache Test identik dengan cache Train/Validation. Penyiapan cache membutuhkan 361,3 detik dan loop evaluasi CPU dengan batch size 4 membutuhkan 26,8 detik, termasuk pembacaan cache.

Sebanyak 1.733 dari 1.784 klip berlabel lolos preprocessing (97,14%). Sebanyak 51 klip gagal ambang minimal delapan frame wajah, sementara 82 video tanpa label dikecualikan sebelum preprocessing. Macro-F1 Test adalah 0,2394 dan akurasi 46,22% (801/1.733).

| Kelas aktual | Prediksi 0 | Prediksi 1 | Prediksi 2 | Prediksi 3 | Recall |
|---|---:|---:|---:|---:|---:|
| 0 · Very Low | 0 | 0 | 4 | 0 | 0,00% (0/4) |
| 1 · Low | 0 | 2 | 63 | 11 | 2,63% (2/76) |
| 2 · High | 57 | 13 | 597 | 196 | 69,18% (597/863) |
| 3 · Very High | 53 | 21 | 514 | 202 | 25,57% (202/790) |

Prediksi kelas mayoritas Train (selalu kelas 2) pada klip Test yang sama memberi akurasi 49,80% dan macro-F1 0,1662. M2 lebih baik menurut macro-F1 dan lebih rendah menurut akurasi. Kinerja pada kelas engagement rendah tetap terbatas, dan kelas 0 hanya mempunyai empat observasi.

Hasil lengkap, cakupan per kelas, serta hash manifest dan checkpoint disimpan di `data/processed/evaluation/m2-epoch9-test.json`. Accuracy dan macro-F1 dihitung ulang dari confusion matrix. Analisis robustness, Grad-CAM, dan benchmark aplikasi masih terbuka.

## 7 Desember 2026 — Demo video di CPU

Demo Streamlit mengunggah satu klip dan menggunakan pipeline wajah yang sama dengan training. Klip yang tidak bisa didekode di 16 posisi atau memiliki kurang dari 8 frame dengan wajah menghasilkan pesan kualitas. Klip yang lolos menampilkan estimasi kelas, empat skor softmax, jumlah frame dengan wajah, dan waktu preprocessing serta inferensi. Salinan sementara video dihapus setelah analisis. Checkpoint diambil dari M2 epoch 9 yang dipilih melalui Validation.

### Benchmark CPU

Benchmark memakai 12 klip Validation, tiga per kelas, dengan satu panggilan warm-up dan empat thread PyTorch CPU. Seluruh 12 klip menghasilkan prediksi. Estimasi waktu mencakup decoding dan crop pada tahap preprocessing, serta konversi tensor dan forward pass pada tahap inferensi.

| Tahap | Median | P95 |
|---|---:|---:|
| Preprocessing | 288,58 ms | 856,59 ms |
| Inferensi | 17,25 ms | 37,59 ms |
| Total analisis per klip | 310,47 ms | 871,65 ms |

Total analisis berasal dari jumlah waktu per klip. Pengukuran tidak mencakup unggah browser, render grafik, atau pemuatan checkpoint sebesar 6,68 MB. Pemuatan model diukur terpisah (79,21 ms). P95 dari 12 klip adalah estimasi kasar. Bukti ada di `data/processed/evaluation/m2-demo-cpu-benchmark.json`.

### Evaluasi praktis

Uji integrasi Streamlit mencakup unggah AVI dari Validation, unggah MP4 hasil konversi, file rusak, dan MP4 tanpa wajah. Kedua klip valid menampilkan prediksi, grafik, dan tiga metrik. Input rusak dan tanpa wajah menghasilkan pesan kualitas tanpa prediksi.

Evaluasi pengguna masih terbuka. Untuk sesi berikutnya, minta peserta yang bersedia menyelesaikan tiga tugas. Gunakan klip yang boleh dipakai untuk demo dan hindari menyimpan rekaman peserta dalam log.

1. Unggah klip valid dan jalankan analisis. Catat apakah peserta menyelesaikan tugas dan berapa lama.
2. Minta peserta menjelaskan prediksi, skor, dan jumlah frame dengan wajah. Catat bagian yang membingungkan.
3. Unggah klip tanpa wajah. Catat apakah peserta memahami pesan kualitas dan tahu cara mencoba lagi.

Gunakan umpan balik ini untuk menilai kegunaan demo. Webcam dan ringkasan sesi masih dalam pengembangan.

## 7 Desember 2026 — Demo kamera kelas

FocusLens sekarang mendukung satu kamera tetap dari tengah bagian depan ruangan. OpenCV mendeteksi beberapa wajah. Tracker menghubungkan kotak wajah berdasarkan tumpang tindih posisi dan memberi ID sementara dalam sesi. Kotak disimpan dalam koordinat relatif agar overlay tetap sejajar saat WebRTC menyesuaikan resolusi. M2 menganalisis setiap urutan wajah secara terpisah. Pada mode langsung, aplikasi mengambil 16 sampel selama sekitar 10 detik dan menampilkan ringkasan jendela terakhir. Track ambigu atau dengan kurang dari delapan deteksi ditampilkan tanpa estimasi.

Pengujian Chrome menggunakan dua klip Validation dari peserta berbeda yang digabung berdampingan pada 960 × 360. Mode unggah serta WebRTC dengan kamera simulasi masing-masing menampilkan dua track dan dua prediksi. Pemeriksaan visual memastikan kotak sejajar pada kedua wajah dan ringkasan terlihat di samping video. Delapan tes otomatis lulus, termasuk pemisahan track, penanganan tumpang tindih ambigu, dan perubahan resolusi frame. Bukti tanpa gambar tersimpan di `data/processed/evaluation/classroom-demo-verification.json`.

Uji ini memverifikasi fungsi stream dan pemisahan track. M2 dilatih dengan crop dari video individu, sehingga akurasi dan cakupan ruang kelas nyata belum diukur. Uji praktis berikutnya memakai kamera fisik dari tengah depan dengan beberapa peserta yang bersedia pada jarak berbeda. Catat peserta yang terdeteksi, track yang terputus, waktu ke ringkasan pertama, dan apakah peserta memahami estimasi serta pesan kualitas. Wajah yang lebih kecil dari ambang detektor 40 × 40 piksel dapat terlewat.

## 7 Desember 2026 — Perbandingan detektor wajah kelas

Mode Video kelas dapat menjalankan Haar dan MediaPipe BlazeFace Full-Range pada klip yang sama. Kamera langsung mendukung pilihan detektor. Tracker dan checkpoint M2 dipakai bersama. Untuk model engagement, kedua jalur memakai batas kotak wajah 40 × 40 piksel dan delapan frame layak. BlazeFace dapat menampilkan track dengan kotak lebih kecil, dengan status **Wajah terlalu kecil** ketika frame layak kurang.

Dalam uji lokal dari dua klip Validation yang digabung, kedua detektor menghasilkan 32 kotak pada 16 sampel frontal dan memberi dua estimasi. Pada versi yang mengecilkan peserta kedua, keduanya memberi satu estimasi. Rata-rata waktu deteksi dan pelacakan di klip frontal adalah 29,71 ms per sampel untuk Haar dan 5,75 ms untuk BlazeFace pada satu pengukuran. Uji integrasi Streamlit memverifikasi tabel perbandingan, callback kamera simulasi BlazeFace memberi dua estimasi, dan sepuluh tes otomatis lulus. Bukti ada di `data/processed/evaluation/classroom-detector-comparison.json`. Kinerja pada kamera fisik dan peserta yang benar-benar menoleh masih terbuka.

### Uji ulang video kelas kiriman pengguna

Video 1080p berdurasi 17,72 detik menunjukkan pergerakan kamera dan pengajar yang sesekali menutupi peserta. Saat tracking ikut memakai 16 sampel estimasi, kedua detektor menghasilkan 20 ID walau jumlah orang yang terlihat per frame jauh lebih sedikit. Pratinjau lama juga memilih frame dengan deteksi terbanyak secara terpisah.

Video unggahan sekarang memakai frame tambahan untuk pelacakan dengan target sekitar 5 Hz untuk klip pendek. Estimasi M2 tetap memakai 16 posisi semula. Pratinjau memakai timestamp tengah yang sama. Pada video kiriman pengguna, kedua jalur memproses 102 frame tracking dan memakai pratinjau detik 9,4.

| Detektor | Kotak di 16 sampel | ID sebelum → sesudah | Estimasi sebelum → sesudah |
|---|---:|---:|---:|
| Haar | 58 | 20 → 15 | 1 → 1 |
| BlazeFace | 54 | 20 → 13 | 2 → 3 |

Pada frame pratinjau yang sama, terlihat kotak BlazeFace di belakang kepala pengajar. Track tersebut tidak menampilkan kelas. Pengujian mengukur fragmentasi dan cakupan pipeline pada satu video, tanpa anotasi identitas track atau engagement. Bukti numerik ada di `data/processed/evaluation/8196808-detector-before.json` dan `data/processed/evaluation/8196808-detector-after.json`.

Mode Kamera langsung kini memeriksa status wajah dan orientasi kepala sekitar setiap 0,2 detik, dengan refresh tabel setiap 0,4 detik. Checkpoint M2 tetap memakai 16 sampel per jendela. Saat kepala berpaling, orientasi tidak terbaca, atau wajah terlewat, label engagement lama disembunyikan. Pada replay lokal, frame kosong yang dimasukkan 0,21 detik setelah hasil pertama membuat status berubah sebelum sampel M2 berikutnya. Tes dengan orientasi simulasi juga memverifikasi bahwa label lama ditahan saat kotak wajah masih ada. Empat belas tes otomatis lulus. Aset Face Landmarker perlu tersedia untuk pemeriksaan orientasi. Latensi webcam fisik belum diukur.

Overlay kamera selanjutnya memakai orientasi sebagai status utama. Target sampling status menjadi 0,15 detik dan refresh tabel 0,25 detik. Setiap track memakai tiga pengukuran stabil untuk menetapkan arah depan awal. Perubahan yaw 10° atau pitch 12° memicu status Menoleh, dengan ambang pemulihan lebih rendah untuk mengurangi perubahan label akibat jitter. Uji otomatis mendeteksi perubahan yaw simulasi 11° sebelum sampel M2 berikutnya. Pada replay klip 1080p, pemrosesan status CPU memiliki median 54,06 ms dan P95 75,40 ms pada 30 pembaruan, di luar WebRTC dan inferensi M2. Tidak ada ground truth sudut di klip tersebut. Aset dan model tidak mengukur arah pandangan mata. Lima belas tes otomatis lulus.

### Perbaikan kamera dan tampilan engagement

Laporan webcam menunjukkan status Menoleh saat peserta menghadap kamera, sekaligus mengosongkan engagement meski 16 dari 16 sampel layak. Kamera kini memakai lima pengukuran stabil untuk acuan tiap track serta menyediakan tombol kalibrasi ulang. Perubahan arah terukur dari acuan itu. Estimasi M2 dari jendela terakhir tampil di kolom sendiri selama wajah masih terdeteksi.

Demo memakai BlazeFace di semua mode. Proses deteksi, pelacakan, dan inferensi berjalan di luar alur pratinjau dan mengambil sampel terbaru yang tersedia saat CPU sibuk. Browser meminta resolusi 1280 × 720 pada 15 fps sebagai preferensi dan aplikasi menampilkan resolusi masukan aktual.

Pengujian browser memakai gabungan dua video DAiSEE Validation sebagai unggahan dan sumber kamera simulasi. Kedua jalur menghasilkan estimasi untuk dua track. Enam belas tes otomatis lulus. Latensi, kualitas gambar, dan ketepatan arah kepala pada webcam fisik masih perlu diuji. Hasil lokal tersimpan di `data/processed/evaluation/classroom-demo-verification.json`.

### Pembaruan engagement selama kamera berjalan

Kamera kini menampilkan kelas M2 di bawah kotak wajah dan di tabel. Setelah 16 sampel pertama terkumpul, sampel baru menggantikan yang terlama dan memicu inferensi dengan target sekitar 0,67 detik. Jendela sekitar 10 detik mempertahankan rentang input model. Jika track hilang, label lama disembunyikan dan prediksi untuk ID yang sama menunggu minimal delapan crop baru.

Pada replay video kelas 1080p dengan BlazeFace, Face Landmarker, dan checkpoint M2, pembaruan pertama terjadi di detik 10,0. Dari 12 pembaruan, tujuh menghasilkan setidaknya satu estimasi. Median selang pembaruan pada timestamp video adalah 0,60 detik. Median pemrosesan CPU saat ada estimasi adalah 69,1 ms. Pengukuran ini memakai replay lokal tanpa WebRTC.
