# Dataset dan kontrak fitur RAVDESS

## Sumber resmi, versi, checksum, atribusi, dan lisensi

| Atribut | Nilai |
| --- | --- |
| Dataset | The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) — Speech Audio-Only |
| Arsip resmi | `Audio_Speech_Actors_01-24.zip` (208.468.073 byte, 1.440 berkas WAV 48 kHz 16-bit) |
| Tautan resmi | <https://zenodo.org/records/1188976> |
| DOI | `10.5281/zenodo.1188976` |
| Versi arsip | `1.0.0` (rilis Zenodo April 2018, Record ID `1188976`) |
| Checksum arsip resmi (MD5) | `bc696df654c87fed845eb13823edef8a` |
| Checksum arsip resmi (SHA-256) | `5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657` |
| Lisensi | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`) |
| Atribusi | Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English*. PLoS ONE 13(5): e0196391. <https://doi.org/10.1371/journal.pone.0196391> |

Kewajiban lisensi `CC BY-NC-SA 4.0`: cantumkan atribusi kepada pencipta asli, gunakan hanya untuk tujuan non-komersial, dan bagikan karya turunan dengan lisensi yang sama. Berkas audio mentah (`data/raw/wavs/`) dan arsip `.zip` (`data/*.zip`) tidak di-commit ke Git dan tidak diunggah ke remote DVC agar distribusi media tetap mengikuti batas izin sumber asli; hanya manifest dan tabel fitur turunan (`data/raw/manifest.csv` dan `data/raw/clips.csv`) yang dilacak oleh DVC.

## Label emosi RAVDESS terpilih

Setiap berkas ucapan mengikuti penamaan resmi `MM-VC-EE-II-SS-RR-AA.wav` dengan `MM=03` (audio-only) dan `VC=01` (speech). Dari delapan kode emosi `EE` RAVDESS, proyek ini memilih **tiga kelas** dengan kontras nada dan energi yang jelas sekaligus menjaga ketidakseimbangan kelas alami untuk metrik utama `macro-F1`:

| Kode `EE` | Label | Percobaan per aktor | Total klip (24 aktor) |
| --- | --- | ---: | ---: |
| `01` | `neutral` | 4 | 96 |
| `04` | `sad` | 8 | 192 |
| `05` | `angry` | 8 | 192 |

Total keseluruhan untuk tiga kelas terpilih adalah 20 klip per aktor × 24 aktor = **480 klip**. Kode emosi lain (`02` *calm*, `03` *happy*, `06` *fearful*, `07` *disgust*, `08` *surprised*) disaring keluar saat ekstraksi.

## Split dataset dan daftar ID aktor

Pembagian bersifat tetap (*actor-disjoint*) berdasarkan `actor_id` (segmen ke-7 `AA` pada nama berkas) untuk mencegah kebocoran suara pembicara antarsplit. Pada RAVDESS, aktor bernomor ganjil adalah laki-laki dan aktor bernomor genap adalah perempuan; setiap split dijaga seimbang gender dan memuat seluruh 3 kelas label:

| Split | Daftar ID aktor | Jumlah aktor (L/P) | Jumlah klip | Peran dalam pipeline |
| --- | --- | --- | ---: | --- |
| `train` | `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14` | 14 (7L / 7P) | 280 | Melatih model v1 |
| `validation` | `15, 16, 17, 18` | 4 (2L / 2P) | 80 | Pemilihan model dan tuning |
| `batch` | `19, 20` | 2 (1L / 1P) | 40 | Simulasi batch baru untuk monitoring & retraining |
| `test` | `21, 22, 23, 24` | 4 (2L / 2P) | 80 | Uji akhir (perbandingan `champion` vs `challenger`) |

## Kontrak kolom manifest

Manifest sumber (`data/raw/manifest.csv`) dihasilkan secara deterministik (urut berdasarkan `actor_id` dan `filepath`) dengan urutan kolom baku berikut:

1. `clip_id`: bilangan bulat positif unik (`1`–`480`).
2. `actor_id`: bilangan bulat ID aktor (`1`–`24`).
3. `split`: salah satu dari `train`, `validation`, `batch`, `test` (ditentukan deterministik dari `actor_id`).
4. `label`: salah satu dari tiga label terpilih (`neutral`, `sad`, `angry`).
5. `filepath`: jalur relatif terhadap direktori WAV mono 16 kHz (`data/raw/wavs/`), contoh: `Actor_01/03-01-01-01-01-01-01.wav`.

## Kontrak tabel fitur dan urutan enam fitur

Tabel fitur hasil ekstraksi (`data/raw/clips.csv`) diawali kolom metadata `clip_id`, `actor_id`, `split`, dan `label`, kemudian diikuti **enam fitur masukan model dalam urutan baku** (sesuai `FEATURE_NAMES` pada `src/features/audio.py`):

1. `pitch_median_hz` — median frekuensi fundamental (Hz) pada bingkai bersuara (`0.0` jika tidak ada bingkai bersuara).
2. `pitch_std_hz` — simpangan baku frekuensi fundamental (Hz) pada bingkai bersuara (`0.0` jika tidak ada bingkai bersuara).
3. `voiced_fraction` — proporsi bingkai bersuara terhadap total bingkai (`0.0`–`1.0`).
4. `rms_mean_dbfs` — rata-rata energi RMS dalam dBFS.
5. `rms_std_dbfs` — simpangan baku energi RMS dalam dBFS.
6. `rms_p95_dbfs` — persentil ke-95 energi RMS dalam dBFS.

Ekstraktor membaca berkas WAV dari `Audio_Speech_Actors_01-24.zip`, menggabungkan kanal ke mono dan melakukan resampling dari 48 kHz ke 16 kHz ke `data/raw/wavs/` (`PCM_16`), lalu memotong sinyal menjadi bingkai 40 ms (640 sampel) setiap 10 ms (160 sampel). Ketika `voiced_fraction == 0`, kedua statistik nada (`pitch_median_hz` dan `pitch_std_hz`) ditulis `0.0`. Dua kali ekspor dari arsip yang sama menghasilkan hash SHA-256 yang identik untuk `manifest.csv` dan `clips.csv`.

## Versioning data dan remote DVC

| Atribut DVC | Nilai |
| --- | --- |
| Remote default (`origin`) | `https://dagshub.com/FadilAlfaizii/RA-mlops-kelompok-04.dvc` |
| Berkas terlacak DVC | `data/raw/manifest.csv` (`data/raw/manifest.csv.dvc`), `data/raw/clips.csv` (`data/raw/clips.csv.dvc`) |
| Pipeline validasi | `dvc.yaml` (stage `validate`, dikunci pada `dvc.lock`) |
| Checksum `manifest.csv` | MD5 `e34efd9605671460848c1b8f29b15055` · SHA-256 `acc5ab708ebf968d544391154e93c2f97ccc1897a86aafda6eed315ff1df6d59` (25.318 byte) |
| Checksum `clips.csv` | MD5 `5dc0ac5d3c60ca569643461b4d133f74` · SHA-256 `3e0837ef57dd445ee910870464644f8d847702b3e9b88ce24bfc3ee3a16acfb1` (44.571 byte) |

### Mengambil versi data yang sama (untuk seluruh anggota tim)

Endpoint `.dvc` DagsHub mewajibkan autentikasi HTTP Basic Auth untuk `dvc pull` maupun `dvc push` (meski repo bersifat publik). Simpan akun dan Access Token DagsHub secara lokal di `.dvc/config.local` (diabaikan otomatis oleh `.dvc/.gitignore`, **jangan** pernah commit token ke Git), lalu tarik data versi commit/tag Git yang diinginkan:

```powershell
git checkout <branch-atau-commit>
python -m dvc remote modify origin --local auth basic
python -m dvc remote modify origin --local user <username-dagshub>
python -m dvc remote modify origin --local password <dagshub-access-token>
python -m dvc pull
python -m dvc repro
```

`dvc pull` mengambil `data/raw/manifest.csv` dan `data/raw/clips.csv` langsung dari remote DagsHub sesuai versi pada commit Git aktif, sedangkan `dvc repro` menjalankan validasi otomatis dan mencetak `manifest_sha256` serta `table_sha256`.

### Mengunggah pembaruan data ke DagsHub (khusus pengelola data)

Setelah kredensial lokal di `.dvc/config.local` terpasang dan perubahan pada `data/raw/manifest.csv` atau `data/raw/clips.csv` dilacak ulang lewat `dvc add`, unggah cache dengan:

```powershell
python -m dvc push
```

### Bukti verifikasi `dvc pull` vs pembangunan ulang dari ZIP

Dari clone bersih di mesin anggota lain:

```powershell
git clone https://github.com/FadilAlfaizii/mlops-kelompok-04.git
cd mlops-kelompok-04
git checkout feat/data-dvc
uv --cache-dir .uv-cache pip install --target .uv-deps --python 3.12 -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .uv-deps).Path
$python = uv --cache-dir .uv-cache python find 3.12

# 1. Pasang kredensial lokal DagsHub, tarik data dari remote DVC, dan catat hash
& $python -m dvc remote modify origin --local auth basic
& $python -m dvc remote modify origin --local user <username-dagshub>
& $python -m dvc remote modify origin --local password <dagshub-access-token>
& $python -m dvc pull
& $python -m src.data.dataset

# 2. Bangun ulang dari arsip resmi RAVDESS ke direktori terpisah dan bandingkan hash
& $python -m src.data.dataset --archive <path-ke>/Audio_Speech_Actors_01-24.zip `
  --manifest data/raw/rebuild_manifest.csv `
  --table data/raw/rebuild_clips.csv `
  --wav-dir data/raw/rebuild_wavs
```

Hasil `table_sha256` dan `manifest_sha256` dari langkah 1 (`dvc pull`) dan langkah 2 (pembangunan ulang dari ZIP) harus identik:
- `table_sha256 = 3e0837ef57dd445ee910870464644f8d847702b3e9b88ce24bfc3ee3a16acfb1`
- `manifest_sha256 = acc5ab708ebf968d544391154e93c2f97ccc1897a86aafda6eed315ff1df6d59`
