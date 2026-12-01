# Dataset dan kontrak fitur RAVDESS

## Sumber resmi, versi, checksum, atribusi, dan lisensi

| Atribut | Nilai |
| --- | --- |
| Dataset | The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) — Speech Audio-Only |
| Arsip resmi | `Audio_Speech_Actors_01-24.zip` (~208,5 MB, 1.440 berkas WAV 48 kHz 16-bit) |
| Tautan resmi | <https://zenodo.org/records/1188976> |
| DOI | `10.5281/zenodo.1188976` |
| Versi arsip | `1.0.0` (rilis Zenodo April 2018, Record ID `1188976`) |
| Checksum arsip resmi (MD5) | `bc696df654c87fed845eb13823edef8a` (`Audio_Speech_Actors_01-24.zip`) |
| Arsip cermin lokal (`data/RAVDESS.zip`) | 450.102.890 byte · MD5 `2da9dcfa685eba9310e57cef7a5afb7e` · SHA-256 `bbe79aacdf07962ba55cc216711066fa113b864f3c360b89197479ca25dda503` |
| Lisensi | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`) |
| Atribusi | Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English*. PLoS ONE 13(5): e0196391. <https://doi.org/10.1371/journal.pone.0196391> |

Kewajiban lisensi `CC BY-NC-SA 4.0`: cantumkan atribusi kepada pencipta asli, gunakan hanya untuk tujuan non-komersial, dan bagikan karya turunan dengan lisensi yang sama. Berkas audio mentah, arsip `.zip`, dan `data/raw/` tidak di-commit ke Git (diabaikan melalui `.gitignore`) dan dikelola menggunakan DVC serta remote lokal.

> Catatan arsip lokal: `data/RAVDESS.zip` (450.102.890 byte) memuat 2.880 entri karena berisi folder `Actor_01`–`Actor_24` (1.440 berkas) sekaligus salinan duplikat di bawah `audio_speech_actors_01-24/` (1.440 berkas). Saat ekstraksi atau pembuatan manifest, hanya direktori `Actor_01`–`Actor_24` yang dipakai sehingga jumlah klip tetap 1.440.

## Label emosi RAVDESS

Setiap berkas ucapan mengikuti penamaan resmi `MM-VC-EE-II-SS-RR-AA.wav` dengan `MM=03` (audio-only) dan `VC=01` (speech). Label diambil dari segmen kode emosi `EE`:

| Kode `EE` | Label | Percobaan per aktor | Total klip (24 aktor) |
| --- | --- | ---: | ---: |
| `01` | `neutral` | 4 | 96 |
| `02` | `calm` | 8 | 192 |
| `03` | `happy` | 8 | 192 |
| `04` | `sad` | 8 | 192 |
| `05` | `angry` | 8 | 192 |
| `06` | `fearful` | 8 | 192 |
| `07` | `disgust` | 8 | 192 |
| `08` | `surprised` | 8 | 192 |

Total keseluruhan adalah 60 klip per aktor × 24 aktor = **1.440 klip**.

## Split dataset dan daftar ID aktor

Pembagian bersifat tetap (*actor-disjoint*) berdasarkan `actor_id` (segmen ke-7 `AA` pada nama berkas) untuk mencegah kebocoran suara pembicara antarsplit. Pada RAVDESS, aktor bernomor ganjil adalah laki-laki dan aktor bernomor genap adalah perempuan; setiap split dijaga seimbang gender dan memuat seluruh 8 kelas emosi:

| Split | Daftar ID aktor | Jumlah aktor (L/P) | Jumlah klip | Peran dalam pipeline |
| --- | --- | --- | ---: | --- |
| `train` | `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14` | 14 (7L / 7P) | 840 | Melatih model v1 |
| `validation` | `15, 16, 17, 18` | 4 (2L / 2P) | 240 | Pemilihan model dan tuning |
| `batch` | `19, 20` | 2 (1L / 1P) | 120 | Simulasi batch baru untuk monitoring & retraining |
| `test` | `21, 22, 23, 24` | 4 (2L / 2P) | 240 | Uji akhir (perbandingan `champion` vs `challenger`) |

## Kontrak kolom manifest

Manifest sumber (misalnya `data/manifest.csv`) mencatat daftar klip hasil pemindaian arsip RAVDESS dengan urutan kolom baku berikut:

1. `clip_id`: bilangan bulat positif unik (`1`–`1440`, urut leksikografis berdasarkan `filepath`).
2. `actor_id`: bilangan bulat ID aktor (`1`–`24`).
3. `split`: salah satu dari `train`, `validation`, `batch`, `test` (ditentukan deterministik dari `actor_id`).
4. `label`: salah satu dari delapan label emosi RAVDESS (`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`).
5. `filepath`: jalur relatif terhadap direktori akar hasil ekstrak arsip (contoh: `Actor_01/03-01-01-01-01-01-01.wav`).

## Kontrak tabel fitur dan urutan enam fitur

Tabel fitur hasil ekstraksi (`data/raw/clips.csv`) diawali kolom metadata `clip_id`, `actor_id`, `split`, dan `label`, kemudian diikuti **enam fitur masukan model dalam urutan baku** (sesuai `FEATURE_NAMES` pada `src/features/audio.py`):

1. `pitch_median_hz` — median frekuensi fundamental (Hz) pada bingkai bersuara (`0.0` jika tidak ada bingkai bersuara).
2. `pitch_std_hz` — simpangan baku frekuensi fundamental (Hz) pada bingkai bersuara (`0.0` jika tidak ada bingkai bersuara).
3. `voiced_fraction` — proporsi bingkai bersuara terhadap total bingkai (`0.0`–`1.0`).
4. `rms_mean_dbfs` — rata-rata energi RMS dalam dBFS.
5. `rms_std_dbfs` — simpangan baku energi RMS dalam dBFS.
6. `rms_p95_dbfs` — persentil ke-95 energi RMS dalam dBFS.

Ekstraktor membaca berkas WAV RAVDESS, menggabungkan kanal ke mono, melakukan resampling dari 48 kHz ke 16 kHz, serta memotong sinyal menjadi bingkai 40 ms (640 sampel) setiap 10 ms (160 sampel). Ketika `voiced_fraction == 0`, kedua statistik nada (`pitch_median_hz` dan `pitch_std_hz`) ditulis `0.0`.
