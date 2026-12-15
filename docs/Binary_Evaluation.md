# Evaluasi FocusLens Low dan High

Evaluasi 15 Desember 2026 memakai dua kelas DAiSEE. Very Low dan Low membentuk **Low**, sedangkan High dan Very High membentuk **High**. Head dua keluaran dilatih pada 5.434 klip Train dengan encoder MobileNetV3-Small beku dari M2 epoch 9. Encoder sumber sebelumnya diadaptasi menggunakan label empat kelas. Statistik normalisasi embedding dihitung dari Train.

## Pemilihan berdasarkan Validation

| Model | Macro-F1 | Akurasi | Recall Low | Precision Low |
|---|---:|---:|---:|---:|
| Head langsung 1:1 | 0,5389 | 86,44% | 20/176 (11,36%) | 20/88 (22,73%) |
| **Head langsung 1:2** | **0,5428** | 83,29% | 30/176 (17,05%) | 30/160 (18,75%) |
| M2, prediksi dikelompokkan | 0,5503 | 86,32% | 24/176 (13,64%) | 24/98 (24,49%) |

Rasio adalah bobot High terhadap Low. Head 1:2 dipilih karena macro-F1 tertinggi di antara kedua head biner langsung. Pemilihan dilakukan sebelum evaluasi Test. Checkpoint ekspor mereproduksi confusion matrix Validation dari training.

## Hasil Test DAiSEE

Test mencakup 1.733 klip yang lolos preprocessing dari 1.784 klip berlabel, dengan 80 Low dan 1.653 High.

| Model | Macro-F1 | Akurasi | Recall Low | Precision Low | False positive Low |
|---|---:|---:|---:|---:|---:|
| Selalu High | **0,4882** | **95,38%** | 0/80 (0%) | — | 0 |
| M2, prediksi dikelompokkan | 0,4746 | 87,19% | 2/80 (2,50%) | 2/146 (1,37%) | 144 |
| **Head langsung 1:2** | **0,4762** | **84,59%** | **5/80 (6,25%)** | **5/197 (2,54%)** | **192** |

| Aktual | Prediksi Low | Prediksi High |
|---|---:|---:|
| Low | 5 | 75 |
| High | 192 | 1.461 |

Model biner menangkap tiga klip Low tambahan dibanding pemetaan M2, dengan 48 false positive tambahan. Macro-F1 masih di bawah baseline selalu High. Hasil berlaku untuk klip DAiSEE yang diproses dengan pipeline offline. Ketepatan label kamera kelas belum diukur dengan data beranotasi.

Artefak lokal tersedia di `data/processed/runs/focuslens-binary-20261215/`. Folder berisi `evaluation.json` dan checkpoint yang sama dengan salinan untuk aplikasi di `data/processed/models/focuslens-binary.pt`. Lihat [README](../README.md) untuk reproduksi dan menjalankan demo.
