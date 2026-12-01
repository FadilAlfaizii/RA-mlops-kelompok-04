
| Anggota                | Branch                 | Tanggung jawab                                              |
| ---------------------- | ---------------------- | ----------------------------------------------------------- |
| Muhammad Dzikra        | `feat/data-dvc`        | Dataset, validasi fitur, pembagian data, dan versioning DVC |
| Khoirul Muttoharoh     | `feat/training-mlflow` | Eksperimen, evaluasi model, dan MLflow Model Registry       |
| Arya Muda Siregar      | `feat/api`             | FastAPI, pemuatan model, log prediksi, dan Docker           |
| Muhammad Fadil Alfaizi | `feat/tests-ci`        | Pengujian lintas fitur dan GitHub Actions                   |
| Muhammad Aqil          | `feat/monitoring`      | Monitoring, deteksi drift, retraining, dan evaluasi promosi |

## Rincian tugas per anggota

**1. Muhammad Dzikra - `feat/data-dvc`**

- Siapkan tabel fitur untuk 148 klip dan dokumentasikan enam statistik nada dan energi yang dipakai, label `neutral`, `tense`, dan `escalated`, serta ID kelompok dialog.
- Validasi skema, tipe data, nilai kosong, rentang fitur, dan label sebelum data dipakai untuk training.
- Buat pembagian yang bisa direproduksi berdasarkan kelompok dialog. Proposal menetapkan 89 klip latih, 30 validasi, 9 batch simulasi dari dialog 13, dan 20 uji akhir dari dialog 14-16. Cek bahwa kelompok dialog tidak bocor antarsplit.
- Konfigurasi DVC dan remote lokal. Dokumentasikan cara mengambil versi data yang sama untuk eksperimen dan batas distribusi media serta anotasi sesuai izin.

**2. Khoirul Muttoharoh - `feat/training-mlflow`**

- Buat pipeline training yang membaca split versi DVC. Jalankan baseline kelas mayoritas, regresi logistik, dan RBF SVM sesuai rencana 13 konfigurasi dalam proposal.
- Catat parameter, versi data, metrik latih dan validasi, serta artefak di MLflow. Pakai macro-F1 sebagai metrik utama, dengan akurasi dan confusion matrix sebagai pelengkap.
- Pilih model awal dari skor macro-F1 validasi, daftarkan ke MLflow Model Registry, dan tetapkan alias `champion`.
- Sediakan fungsi training dan evaluasi yang bisa dipakai ulang oleh Aqil, serta sepakati format input model dengan Arya, terutama nama dan urutan fitur.

**3. Arya Muda Siregar - `feat/api`**

- Implementasikan `GET /health` dan `POST /predict`. Validasi enam fitur masukan dan kembalikan prediksi kelas dengan skema respons yang konsisten.
- Muat model lewat alias `champion` saat API start. Tangani kondisi registry atau model belum tersedia agar status layanan jelas.
- Simpan log prediksi dengan ID atau timestamp, fitur yang diperlukan monitoring, prediksi, dan versi model. Sepakati dengan Aqil cara mencocokkan log dengan label batch.
- Siapkan `Dockerfile` dan `docker-compose.yml`, lalu verifikasi endpoint dari container.

**4. Muhammad Fadil Alfaizi - `feat/tests-ci`**

- Buat workflow GitHub Actions untuk menjalankan Ruff, pytest, dan build Docker pada push dan pull request, sesuai proposal.
- Siapkan fixture kecil yang bisa dijalankan di CI tanpa mengunduh dataset asli. Cakup validasi fitur dan split, kontrak API, serta aturan pemicu retraining dan promosi model.
- Koordinasikan test integrasi lintas fitur. Pemilik fitur tetap menyertakan test untuk perubahan masing-masing supaya CI bisa menilai PR tersebut.
- Setelah workflow menghasilkan check di GitHub, jadikan check itu **required** lewat branch protection atau ruleset `main` agar PR yang gagal tertahan.

**5. Muhammad Aqil - `feat/monitoring`**

- Pakai batch baru berlabel dari dialog 13 untuk menghitung macro-F1. Bandingkan hasilnya dengan skor validasi `champion`, lalu bandingkan distribusi fitur batch dengan data latih memakai uji KS dan koreksi Holm.
- Picu retraining jika macro-F1 turun minimal **0,05**, atau jika drift memenuhi statistik KS minimal **0,30** dan signifikan pada taraf **0,05** setelah koreksi Holm.
- Pakai ulang pipeline training untuk melatih model dengan tambahan batch baru, lalu daftarkan hasilnya sebagai `challenger`.
- Evaluasi `champion` dan `challenger` pada **set uji akhir yang sama**. Promosikan `challenger` hanya jika macro-F1 mencapai minimal **0,35** dan unggul minimal **0,01**. Jika lolos, perbarui alias `champion` dan verifikasi versi baru termuat saat API restart.

## Urutan PR ke `main`

Mulai dari **CI dasar** supaya PR fitur berikutnya langsung punya check. Setelah itu, urutan dependensi utamanya **data  training  API  monitoring**. Pengerjaannya bisa paralel setelah tim menyepakati skema enam fitur, kontrak model di registry, dan format log prediksi. Kalau monitoring dan retraining sudah cukup besar untuk direview terpisah, Aqil bisa pecah bagian retraining ke `feat/retraining`.
