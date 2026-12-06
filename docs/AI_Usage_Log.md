# Log Penggunaan AI

| Tanggal | Alat | Komponen dan kontribusi | Verifikasi | Keputusan |
|---|---|---|---|---|
| 2026-12-01 | ChatGPT/Codex | Membandingkan rencana dengan dokumen tugas. | Membaca dokumen BINUS versi 2025/2026 dan 2026/2027. | Rencana memakai dokumen 2026/2027 sebagai acuan utama. |
| 2026-12-01 | Codex | Menulis skrip audit, tes, dan dokumentasi. | Menjalankan audit pada dataset lokal, membandingkan hash output antareksekusi, dan menjalankan tes pytest. | Aturan label dan batas audit dicatat di status proyek untuk ditinjau anggota tim. |
| 2026-12-01 | Codex | Membuat pemeriksaan SHA-256 dan uji preprocessing serta cache di CPU. | Menjalankan pemeriksaan pada 9.067 video dan menguji baca-tulis cache pada 24 klip nyata. | Gunakan hasil untuk verifikasi fungsi awal. Keputusan detektor dan fallback dicatat di status proyek. |
| 2026-12-01 | Codex | Menulis audit decoding, generator EDA, dan notebook awal. | Memeriksa tiga posisi pada setiap video lokal, menghasilkan grafik, memeriksa grafik secara visual, dan menjalankan kode notebook. | Simpan cakupan audit dan keterbatasan sampling di status proyek. |
| 2026-12-01 | Codex | Membuat cache yang dapat dilanjutkan, baseline B0, dan dokumentasi handoff GPU. | Memverifikasi 64 cache dan pemakaian ulang, satu langkah optimizer, satu epoch pilot CPU, serta pemuatan checkpoint untuk inferensi. | Gunakan pilot sebagai bukti fungsi dan pindahkan profiling training ke mesin GPU. |
| 2026-12-04 | Codex | Implementasi MobileNetV3-Small M0–M2 dan revisi panduan GPU. | Menjalankan pelatihan satu batch per konfigurasi, membandingkan state sebelum dan sesudah training, memuat checkpoint di CPU, serta memeriksa pembobotan pada subset Train yang tidak seimbang. | Gunakan M1 untuk pilot GPU dan M0–M2 untuk eksperimen utama. |
| 2026-12-05 | Codex | Menjalankan builder cache Train/Validation penuh dan menulis audit cache. | Membaca ulang semua arsip, mencocokkan jumlah per kelas, membandingkan 64 arsip dengan pilot, dan memverifikasi penggunaan ulang hasil. | Pakai cache yang sama untuk M0–M2 dan laporkan penolakan per kelas. |
| 2026-12-07 | Codex | Menulis skrip evaluasi Test dan mengevaluasi M2 epoch 9 di CPU. | Mencocokkan fingerprint cache, membaca ulang arsip Test, dan menghitung ulang macro-F1 serta akurasi dari confusion matrix. | Laporkan cakupan preprocessing dan hasil tiap kelas. |
