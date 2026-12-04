# Handoff Training FocusLens

## Titik serah terima

Laptop CPU dipakai untuk audit, EDA, verifikasi preprocessing dan cache, serta uji fungsi baseline. Mesin GPU mengambil alih saat mulai mengukur throughput training dan kebutuhan VRAM. Pembuatan cache bisa berjalan di CPU pada mesin yang memiliki salinan DAiSEE, termasuk mesin training.

## Pilot GPU

Pilot 4 Desember 2026 berhasil pada RTX 3060 dengan batch size 4. Untuk tahap berikutnya, siapkan dataset lengkap dan ukur throughput setelah warm-up sebelum menetapkan durasi eksperimen. Lingkungan GPU pilot menggunakan `opencv-python==4.12.0.88` dan `numpy==2.2.6` setelah instalasi OpenCV awal di mesin tersebut gagal menyediakan `CascadeClassifier`. Lihat pengukuran dan batas pilot di [status proyek](Project_Status.md).

1. Ambil kode FocusLens dan siapkan salinan DAiSEE sesuai ketentuan akses. Siapkan Python, OpenCV, NumPy, dan build PyTorch CUDA yang kompatibel dengan perangkat dan driver mesin training. Jalankan perintah berikut dari root proyek dengan interpreter environment tersebut.
2. Cek ketersediaan CUDA. Catat versi PyTorch, perangkat, dan VRAM untuk laporan.

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))"
```

3. Buat ulang audit dan cache pilot. Gunakan path cache yang dicetak oleh perintah terakhir.

```powershell
python scripts/audit_dataset.py
python scripts/check_video_duplicates.py
python scripts/audit_video_decode.py
python scripts/build_frame_cache.py --limit-per-class 8
```

4. Jalankan B0 pada subset Train/Validation dengan batch size 4. Simpan output pada folder tersendiri per percobaan. Catat waktu, batch size, dan penggunaan VRAM, lalu tentukan ukuran batch yang stabil.

```powershell
python scripts/train_b0.py --cache <path-cache> --output data/processed/runs/b0-gpu-pilot --device cuda --batch-size 4 --epochs 1
```

5. Buat cache Train/Validation penuh dengan menjalankan `python scripts/build_frame_cache.py` tanpa limit. Periksa status per klip dan distribusi pengecualian pada tiap kelas sebelum training penuh. Jalankan perintah B0 dengan path output baru dan jumlah epoch yang disepakati. Gunakan metrik Validation untuk memilih checkpoint. Jadwalkan evaluasi Test setelah konfigurasi dikunci.

## Kembalikan hasil ke tim

- Sertakan konfigurasi run, versi library, informasi hardware, hasil training dan validation, serta checkpoint terbaik.
- Simpan cache, dataset, dan checkpoint secara lokal. Bagikan artefak dengan tim sesuai ketentuan akses DAiSEE.
- Script training saat ini mencakup B0. E1–E5, resume training, dan evaluasi final masih merupakan pekerjaan pengembangan.
