# Speech Emotion Recognition

## Deskripsi masalah dan dataset

Proyek akhir MLOps Kelompok 04, mengklasifikasikan emosi ucapan dalam klip dialog bahasa Inggris Amerika Utara ke dalam tiga kelas terpilih RAVDESS: `neutral`, `sad`, dan `angry`. Model menggunakan enam fitur audio yang merangkum nada, proporsi bingkai bersuara, dan energi klip.

Sumber data resmi adalah arsip audio ucapan **RAVDESS** (*The Ryerson Audio-Visual Database of Emotional Speech and Song*), berkas `Audio_Speech_Actors_01-24.zip` (Zenodo Record `1188976`, versi `1.0.0`, MD5 `bc696df654c87fed845eb13823edef8a`). Arsip lengkap berisi 1.440 klip WAV (48 kHz, 16-bit) dari 24 aktor profesional (12 laki-laki, 12 perempuan). Dari arsip resmi tersebut dipilih tiga kelas emosi (`neutral`, `sad`, `angry`) yang menghasilkan **480 klip** (20 klip per aktor: 4 `neutral`, 8 `sad`, 8 `angry`). Dataset dilisensikan di bawah **CC BY-NC-SA 4.0** dengan atribusi kepada Steven R. Livingstone dan Frank A. Russo (2018), DOI `10.5281/zenodo.1188976`.

| Split | Daftar ID aktor | Jumlah aktor | Jumlah klip |
| --- | --- | ---: | ---: |
| Latih (`train`) | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 | 14 | 280 |
| Validasi (`validation`) | 15, 16, 17, 18 | 4 | 80 |
| Batch monitoring (`batch`) | 19, 20 | 2 | 40 |
| Uji akhir (`test`) | 21, 22, 23, 24 | 4 | 80 |

Pembagian mengikuti ID aktor (`actor_id`) agar suara aktor yang sama tidak bocor antarsplit dan setiap split tetap seimbang gender (aktor ganjil laki-laki, aktor genap perempuan) serta memuat seluruh tiga kelas terpilih. Aktor 19–20 menyimulasikan batch data baru untuk monitoring, sedangkan aktor 21–24 disimpan untuk evaluasi akhir. Lihat [Kontrak dataset dan fitur](data/README.md) untuk detail checksum, atribusi, lisensi, kolom manifest, dan urutan fitur.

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

[Rincian pembagian tugas](instruksi-per-branch.md)

## Persiapan data dan pengujian lokal

Dari root repo, gunakan Python 3.12 dan letakkan arsip resmi RAVDESS `Audio_Speech_Actors_01-24.zip` dari [Zenodo Record 1188976](https://zenodo.org/records/1188976) pada `data/Audio_Speech_Actors_01-24.zip` (verifikasi MD5 `bc696df654c87fed845eb13823edef8a`).

```powershell
uv --cache-dir .uv-cache pip install --target .uv-deps --python 3.12 -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .uv-deps).Path
$python = uv --cache-dir .uv-cache python find 3.12
& $python -m src.data.dataset --archive data/Audio_Speech_Actors_01-24.zip
& $python -m src.data.dataset
& $python -m pytest tests -q
& $python -m ruff check src tests
```

CLI mengekstrak dan mengonversi klip terpilih ke WAV mono 16 kHz pada `data/raw/wavs/`, menulis manifest (`data/raw/manifest.csv`) serta tabel enam fitur (`data/raw/clips.csv`), lalu mencetak jumlah klip per split dan checksum SHA-256 yang deterministik. Gunakan `--manifest`, `--table`, dan `--wav-dir` bila ingin mengarahkan keluaran ke lokasi lain.
