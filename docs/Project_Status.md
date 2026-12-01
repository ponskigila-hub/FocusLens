# Status FocusLens

## 1 Desember 2026

Tahap aktif adalah Phase 2 — Dataset Engineering. Audit metadata sudah dijalankan pada salinan DAiSEE lokal. Pengembangan dan uji lokal memakai CPU. Training penuh direncanakan di perangkat GPU anggota tim. Virtual environment lokal memakai Python 3.11.9 dan memiliki OpenCV, NumPy, serta pytest. PyTorch belum terpasang di environment ini.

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
- Berikutnya, periksa duplikasi berdasarkan isi file, uji decoding dan sampling 16 frame pada subset Train/Validation di CPU, lalu verifikasi deteksi wajah dan cache.
- Setelah PyTorch CPU tersedia, jalankan satu langkah training baseline B0 pada subset. Profilkan waktu dan batch size pada perangkat GPU sebelum eksperimen penuh. Belum ada checkpoint, metrik, atau hasil training.
