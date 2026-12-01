# Speech Emotion Recognition

## Deskripsi masalah dan dataset

Proyek akhir MLOps Kelompok 04, mengklasifikasikan emosi dalam klip dialog sebagai `neutral`, `tense`, atau `escalated`. Model menggunakan enam fitur audio yang merangkum nada, proporsi bingkai bersuara, dan energi klip.

Dataset berisi 148 klip beranotasi dari satu adegan film *Anatomy of a Fall* (2023). Anotasi dan WAV praproses berasal dari salinan lokal PSD. Izin distribusi media dan anotasi belum didokumentasikan.

| Split | Dialog | Jumlah klip |
| --- | --- | ---: |
| Latih | 1, 2, 5, 7, 9, 10 | 89 |
| Validasi | 3, 4, 6, 8, 11, 12 | 30 |
| Batch monitoring | 13 | 9 |
| Uji akhir | 14, 15, 16 | 20 |

Pembagian mengikuti ID dialog agar klip dari dialog yang sama berada dalam satu split. Dialog 13 menyimulasikan batch data baru untuk monitoring. Dialog 14–16 disimpan untuk evaluasi akhir. [Kontrak dataset dan fitur](data/README.md)

## Diagram arsitektur pipeline

## Cara menjalankan dari nol

## Tautan atau screenshot MLflow

## Hasil v1 vs v2

## Pembagian tugas anggota

| Anggota | Branch | Tanggung jawab |
| --- | --- | --- |
| Muhammad Dzikra | `feat/data-dvc` | Ekstraksi dan validasi fitur, pembagian dataset, dan versioning DVC (K1) |
| Khoirul Muttoharoh | `feat/training-mlflow` | Training, pelacakan eksperimen, evaluasi model, dan MLflow Model Registry (K2–K3) |
| Arya Muda Siregar | `feat/api` | Pemuatan model melalui alias registry, endpoint FastAPI, log prediksi, dan Docker Compose (K3–K4) |
| Muhammad Fadil Alfaizi | `feat/tests-ci` | Pengujian lintas fitur dan GitHub Actions (K5) |
| Muhammad Aqil | `feat/monitoring` | Monitoring kinerja, deteksi drift, retraining, dan evaluasi promosi model (K6–K7) |

[Checklist dan status per branch](todo.md) · [Rincian pembagian tugas](instruksi-per-branch.md)

## Persiapan data dan pengujian lokal

Dari root repo, gunakan Python 3.12 dan salinan lokal PSD dengan anotasi serta WAV praproses. Contoh berikut memakai direktori PSD yang bersebelahan dengan repo tim.

```powershell
uv --cache-dir .uv-cache pip install --target .uv-deps --python 3.12 -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .uv-deps).Path
$python = uv --cache-dir .uv-cache python find 3.12
& $python -m src.data.dataset --annotations ../psd/data/annotations/argument_split.csv --source-root ../psd
& $python -m src.data.dataset
& $python -m pytest tests -q
& $python -m ruff check src tests
```

CLI mencetak jumlah klip per split dan SHA-256 tabel. Gunakan `--table` untuk memilih lokasi tabel lain.

Ekstraktor fitur serta fungsi model dan evaluasi berasal dari PSD. Adapter dataset mengacu pada prototipe lokal `psd-mlops`.