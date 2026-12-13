# Handoff GPU: M6 (M2 + augmentasi) dengan tiga seed

Tujuan: menguji apakah augmentasi Train-only mengurangi gap Train–Validation M2 dan memperbaiki recall kelas rendah. Keputusan **hanya** memakai Validation. Jangan menjalankan evaluasi Test.

## Apa yang berubah

`scripts/train_mobilenet.py` punya eksperimen baru `M6`: arsitektur, loss berbobot, learning rate, dan anggaran sama dengan M2. Bedanya, setiap klip Train mendapat satu undian augmentasi yang sama untuk ke-16 frame: crop acak 85–100% lalu resize ke 112, brightness ×0,7–1,3, contrast ×0,8–1,2, blur σ=1 dengan peluang 0,3, dan flip horizontal dengan peluang 0,5. Validation tidak diaugmentasi. Parameter tercatat di `config.augmentation` pada `history.json`.

Karena hasil satu seed tidak cukup untuk membandingkan selisih kecil, M2 diulang dengan seed 43 dan 44 (seed 42 sudah ada), dan M6 dijalankan dengan seed 42, 43, 44. Total lima run.

## Persiapan

1. Ambil kode terbaru FocusLens (termasuk `scripts/train_mobilenet.py` dan `tests/test_augmentation.py`).
2. Pakai environment GPU yang sama dengan run M0–M2 (PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128) bila masih ada. Catat versi bila berbeda.
3. Salin folder cache `data/processed/frame_cache/f40f993aef2e6c1d/` (Train dan Validation, sekitar 3,18 GB) ke path yang sama. Jangan membangun ulang cache.
4. Dari root proyek:

```powershell
python -m pytest -q tests/test_augmentation.py   # lewati jika pytest belum terpasang
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

## Jalankan

```powershell
$cache = 'data\processed\frame_cache\f40f993aef2e6c1d'
$env:TORCH_HOME = Join-Path (Get-Location) 'data/processed/torch'
New-Item -ItemType Directory -Force data\processed\runs\multiseed | Out-Null
$runs = @(@('M2', 43), @('M2', 44), @('M6', 42), @('M6', 43), @('M6', 44))
foreach ($r in $runs) {
    $out = "data\processed\runs\multiseed\$($r[0])-seed$($r[1])"
    python -u scripts/train_mobilenet.py --experiment $r[0] --cache $cache --output $out --device cuda --batch-size 4 --epochs 10 --seed $r[1] *>&1 | Tee-Object "$out-console.txt"
    if ($LASTEXITCODE -ne 0) { throw "Training gagal pada $($r[0]) seed $($r[1])" }
}
```

Perkiraan waktu: M2 penuh butuh sekitar 14 menit di RTX 3060. Augmentasi berjalan di CPU sehingga M6 mungkin lebih lambat. Perkiraan total 1,5–2 jam untuk lima run. Ini estimasi, catat waktu sebenarnya.

## Bandingkan (per seed, di Validation)

Seed 42 memakai M2 referensi yang sudah ada:

```powershell
python -m scripts.check_validation_candidate --reference data/processed/runs/mobilenet-full-20261206/M2-full/history.json --candidate data/processed/runs/multiseed/M6-seed42/history.json --output data/processed/evaluation/m6-seed42-validation-gate.json
foreach ($s in 43, 44) {
    python -m scripts.check_validation_candidate --reference "data/processed/runs/multiseed/M2-seed$s/history.json" --candidate "data/processed/runs/multiseed/M6-seed$s/history.json" --output "data/processed/evaluation/m6-seed$s-validation-gate.json"
}
```

## Kirim balik

- Folder `data/processed/runs/multiseed/` lengkap (setiap run: `history.json`, `best.pt`, `latest.pt`, dan file console).
- Tiga file `m6-seed*-validation-gate.json`.
- Output perintah cek versi dan nama GPU, serta waktu total.

Jangan mengganti checkpoint demo M2. Keputusan memakai M6 dibuat setelah rata-rata dan rentang tiga seed dibandingkan dengan M2.
