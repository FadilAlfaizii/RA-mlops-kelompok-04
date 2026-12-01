# Status proyek per branch

## Done

### Muhammad Dzikra — `feat/data-dvc`

- [x] Port [ekstraktor enam fitur](src/features/audio.py) dan [ekspor serta validasi tabel](src/data/dataset.py). Dua ekspor lokal menghasilkan hash identik dan split 89/30/9/20.

### Khoirul Muttoharoh — `feat/training-mlflow`

- [x] Port [fungsi model dasar dan evaluasi](src/models/core.py) untuk baseline mayoritas, regresi logistik, dan RBF-SVM.

### Arya Muda Siregar — `feat/api`

- [x] Dokumentasikan [nama dan urutan enam fitur](data/README.md) untuk kontrak input.

### Muhammad Fadil Alfaizi — `feat/tests-ci`

- [x] Tambahkan [fixture dan pengujian fondasi](tests/test_foundation.py) untuk ekstraksi, data, dan model. Seluruh 10 kasus pytest dan pemeriksaan Ruff lulus dengan dependensi dari requirements.txt yang dipasang melalui uv.

### Muhammad Aqil — `feat/monitoring`

- [x] Tetapkan [batch dialog 13 dan set uji akhir dialog 14–16](data/README.md).

## To-Do

### Muhammad Dzikra — `feat/data-dvc`

- [ ] Versikan tabel dengan DVC, siapkan remote lokal, dokumentasikan izin penggunaan data, dan verifikasi `dvc pull`.

### Khoirul Muttoharoh — `feat/training-mlflow`

- [ ] Jalankan 13 konfigurasi dan tuning dengan nested runs. Catat parameter, metrik, versi data, commit, dan artefak di MLflow.
- [ ] Daftarkan model awal berdasarkan macro-F1 validasi dan set alias `champion`.

### Arya Muda Siregar — `feat/api`

- [ ] Implementasikan `GET /health` dan `POST /predict`, validasi enam fitur, serta muat model dari alias `champion`.
- [ ] Catat permintaan, prediksi, waktu, dan versi model. Verifikasi endpoint melalui Docker Compose.

### Muhammad Fadil Alfaizi — `feat/tests-ci`

- [x] Konfigurasi `quality checks status` yang menjalankan Ruff dan pytest.
- [ ] Lengkapi pengujian lintas fitur, termasuk API dan monitoring.  Build Docker lewat GitHub Actions.
- [ ] Tambahkan badge CI dan jadikan check wajib untuk `main`.

### Muhammad Aqil — `feat/monitoring`

- [ ] Laporkan drift dan macro-F1 batch. Picu retraining jika F1 turun minimal 0,05 atau KS minimal 0,30 dan signifikan setelah koreksi Holm pada taraf 0,05.
- [ ] Daftarkan model hasil retraining sebagai `challenger`, bandingkan dengan `champion` pada set uji yang sama, lalu promosikan jika macro-F1 minimal 0,35 dan unggul minimal 0,01. Verifikasi versi aktif lewat `/health`.
