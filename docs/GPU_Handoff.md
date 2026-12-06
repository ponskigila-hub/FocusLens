# Handoff Training FocusLens

## Titik serah terima

Laptop CPU dipakai untuk audit, EDA, verifikasi preprocessing dan cache, serta uji fungsi baseline. Mesin GPU mengambil alih saat mulai mengukur throughput training dan kebutuhan VRAM. Pembuatan cache bisa berjalan di CPU pada mesin yang memiliki salinan DAiSEE, termasuk mesin training.

## Pilot GPU

Pilot M1 tanggal 5 Desember 2026 lulus dengan batch size 4 selama dua epoch. Cache Train/Validation penuh sudah tersedia di laptop proyek. Untuk melanjutkan dari cache penuh, gunakan langkah 5. [Hasil pilot](Project_Status.md#5-desember-2026--pilot-m1-di-gpu)

Pilot Custom CNN B0 tanggal 4 Desember 2026 berhasil pada RTX 3060 dengan batch size 4. Pilot selanjutnya memakai M1 untuk mengukur kebutuhan MobileNetV3 saat sebagian backbone ikut dilatih. Lingkungan GPU pilot B0 menggunakan `opencv-python==4.12.0.88` dan `numpy==2.2.6` setelah instalasi OpenCV awal di mesin tersebut gagal menyediakan `CascadeClassifier`. Lihat pengukuran dan batas pilot di [status proyek](Project_Status.md).

1. Ambil kode FocusLens dan siapkan salinan DAiSEE sesuai ketentuan akses. Siapkan Python, OpenCV, NumPy, serta pasangan PyTorch dan TorchVision dengan build CUDA yang kompatibel. MobileNetV3 mengunduh bobot ImageNet dari PyTorch saat pertama dipakai. Jalankan perintah berikut dari root proyek dengan interpreter environment tersebut.
2. Cek ketersediaan CUDA. Catat versi PyTorch, perangkat, dan VRAM untuk laporan.

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))"
```

3. Buat ulang audit dan cache pilot. Gunakan path cache yang dicetak oleh perintah terakhir.

```powershell
python scripts/audit_dataset.py
python scripts/check_video_duplicates.py
python scripts/audit_video_decode.py
python scripts/build_frame_cache.py --limit-per-class 8
```

4. Jalankan M1 pada subset Train/Validation dengan batch size 4 sebagai titik awal. Ganti nilai `$cache` dengan path yang dicetak skrip cache. Jalankan dua epoch untuk melihat waktu setelah pemanasan awal. `history.json` mencatat waktu train/validation dan puncak memori allocator PyTorch per epoch.

```powershell
$cache = 'data/processed/frame_cache/GANTI_DENGAN_ID_CACHE'
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
python scripts/train_mobilenet.py --experiment M1 --cache $cache --output data/processed/runs/m1-gpu-pilot --device cuda --batch-size 4 --epochs 2
```

5. Gunakan direktori cache penuh yang mencakup arsip `.npz` dan laporan `.json` per klip. Jika akses memungkinkan, pakai salinan cache proyek sekitar 3,18 GB agar M0–M2 memakai klip yang sama. Untuk membangun ulang di mesin GPU, jalankan `python scripts/build_frame_cache.py --workers 8` tanpa limit dan audit hasilnya terhadap manifest penuh. Konfirmasi jumlah dan ID klip yang lolos sebelum membandingkan run antar-mesin.

```powershell
$cache = 'data/processed/frame_cache/f40f993aef2e6c1d'
python scripts/train_mobilenet.py --experiment M1 --cache $cache --output data/processed/runs/m1-gpu-profile --device cuda --batch-size 4 --epochs 2 --max-batches 100
```

Ganti path cache bila dibangun ulang. Profil ini membatasi Train dan Validation masing-masing hingga 100 batch per epoch. Profil selesai pada 6 Desember 2026. Batch size 4 berhasil dan epoch kedua membutuhkan 7,597 detik.

6. Jalankan ketiga eksperimen dengan cache, batch size, seed, dan anggaran epoch yang sama. Gunakan 10 epoch sebagai anggaran awal. Perintah berikut memproses semua batch Train/Validation dan memberi direktori output tersendiri untuk tiap eksperimen.

```powershell
$cache = 'data/processed/frame_cache/f40f993aef2e6c1d'
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
foreach ($experiment in 'M0', 'M1', 'M2') {
    python scripts/train_mobilenet.py --experiment $experiment --cache $cache --output "data/processed/runs/$experiment-full" --device cuda --batch-size 4 --epochs 10 --seed 42
    if ($LASTEXITCODE -ne 0) { throw "Training gagal pada $experiment" }
}
```

Simpan `history.json`, `best.pt`, dan `latest.pt` dari setiap run. Bandingkan macro-F1 Validation dan recall per kelas. Evaluasi Test setelah konfigurasi dikunci.

## Kembalikan hasil ke tim

- Sertakan konfigurasi run, versi library, informasi hardware, hasil training dan validation, serta checkpoint terbaik.
- Simpan cache, dataset, dan checkpoint secara lokal. Bagikan artefak dengan tim sesuai ketentuan akses DAiSEE.
- B0 tersedia sebagai pilot lama. Resume training dan evaluasi final masih dalam pengembangan.
