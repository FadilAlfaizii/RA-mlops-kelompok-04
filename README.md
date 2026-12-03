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

Pembagian mengikuti ID aktor (`actor_id`) agar suara aktor yang sama tidak bocor antarsplit dan setiap split tetap seimbang gender (aktor ganjil laki-laki, aktor genap perempuan) serta memuat seluruh tiga kelas terpilih. Aktor 19–20 menyimulasikan batch data baru untuk monitoring, sedangkan aktor 21–24 disimpan untuk evaluasi akhir. Lihat [Kontrak dataset dan fitur](data/README.md) untuk detail checksum, atribusi, lisensi, kolom manifest, urutan fitur, dan versioning DVC.

## Diagram arsitektur pipeline

## Cara menjalankan dari nol

### 1. Clone repo, pasang dependensi, dan ambil data versi DVC

Remote DVC tim dikonfigurasi sebagai default (`origin`) pada DagsHub:
`https://dagshub.com/FadilAlfaizii/RA-mlops-kelompok-04.dvc`.

Dari clone bersih tanpa mengunduh arsip ZIP 208 MB, siapkan kredensial lokal DagsHub (tersimpan di `.dvc/config.local`, diabaikan otomatis oleh Git — diperlukan DagsHub untuk `dvc pull` maupun `dvc push`), lalu jalankan:

```powershell
git clone https://github.com/FadilAlfaizii/mlops-kelompok-04.git
cd mlops-kelompok-04
uv --cache-dir .uv-cache pip install --target .uv-deps --python 3.12 -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .uv-deps).Path
$python = uv --cache-dir .uv-cache python find 3.12
& $python -m dvc remote modify origin --local auth basic
& $python -m dvc remote modify origin --local user <username-dagshub>
& $python -m dvc remote modify origin --local password <dagshub-access-token>
& $python -m dvc pull
& $python -m dvc repro
& $python -m pytest tests -q
& $python -m ruff check src tests
```

Perintah `dvc pull` mengunduh `data/raw/manifest.csv` dan `data/raw/clips.csv` sesuai versi pada commit Git aktif, lalu `dvc repro` menjalankan stage `validate` pada [dvc.yaml](dvc.yaml) untuk memverifikasi skema, nilai fitur, label, pemisahan aktor, dan mencetak hash SHA-256:

- `manifest_sha256`: `acc5ab708ebf968d544391154e93c2f97ccc1897a86aafda6eed315ff1df6d59`
- `table_sha256`: `3e0837ef57dd445ee910870464644f8d847702b3e9b88ce24bfc3ee3a16acfb1`

### 2. Membangun ulang dari ZIP resmi & mencocokkan hash

Untuk memverifikasi bahwa tabel fitur dari `dvc pull` identik dengan hasil pembangunan ulang dari arsip resmi RAVDESS, letakkan `Audio_Speech_Actors_01-24.zip` (MD5 `bc696df654c87fed845eb13823edef8a`) pada `data/Audio_Speech_Actors_01-24.zip`, lalu jalankan:

```powershell
& $python -m src.data.dataset --archive data/Audio_Speech_Actors_01-24.zip
& $python -m dvc status
```

Hash `manifest_sha256` dan `table_sha256` yang tercetak harus sama persis dengan hasil `dvc pull`, dan `dvc status` menampilkan `Data and pipelines are up to date.`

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

Dari root repo, gunakan Python 3.12 dengan salinan arsip resmi RAVDESS `Audio_Speech_Actors_01-24.zip` dari [Zenodo Record 1188976](https://zenodo.org/records/1188976) (verifikasi MD5 `bc696df654c87fed845eb13823edef8a`) atau ambil langsung tabel versi DVC lewat `dvc pull`.

CLI `python -m src.data.dataset --archive data/Audio_Speech_Actors_01-24.zip` mengekstrak dan mengonversi klip terpilih ke WAV mono 16 kHz pada `data/raw/wavs/`, menulis manifest (`data/raw/manifest.csv`) serta tabel enam fitur (`data/raw/clips.csv`), lalu mencetak jumlah klip per split dan checksum SHA-256 yang deterministik. Gunakan `--manifest`, `--table`, dan `--wav-dir` bila ingin mengarahkan keluaran ke lokasi lain. Lihat panduan push/pull DVC lengkap di [data/README.md](data/README.md).
