# FocusLens

FocusLens adalah proyek COMP6826001 yang meneliti estimasi empat tingkat engagement teranotasi dari klip video DAiSEE. Video RGB menjadi input model dan CSV menyediakan label. Target penggunaan aplikasi adalah refleksi belajar sukarela.

## Menjalankan audit di Windows

Jalankan dari root FocusLens. Audit memakai pustaka standar Python dan sudah dijalankan dengan Python 3.11.9 pada CPU. Tes memerlukan pytest di virtual environment.

```powershell
& .\focuslens-venv\Scripts\python.exe scripts/audit_dataset.py
& .\focuslens-venv\Scripts\python.exe -m pytest tests -q
```

Susunan input yang diharapkan adalah `data/raw/DAiSEE/DataSet` dan `data/raw/DAiSEE/Labels`. Gunakan `--root` jika dataset berada di lokasi lain. Gunakan `--output` untuk mengganti direktori hasil. Audit menyimpan `manifest.csv` dan `summary.json` secara lokal di `data/processed/audit`.

Lihat [status proyek dan keputusan audit](docs/Project_Status.md) serta [log penggunaan AI](docs/AI_Usage_Log.md).
