# Project Akhir MLOps
Membangun Dev Lifecycle ML end-to-end: dari eksperimen, deployment, monitoring, hingga re-development

Machine Learning Operations (MLOps) — Minggu 13  
Ahmad Luky Ramdani | Program Studi Sains Data | ITERA

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### Isi Dokumen
1. Tujuan & capaian project
2. Ketentuan umum (kelompok, topik, data)
3. Kriteria project: 7 komponen wajib
4. Tools yang harus digunakan
5. Struktur repositori & alur kerja
6. Tahapan & jadwal (Minggu 13–15)
7. Pengumpulan project
8. Presentasi & live demo
9. Kriteria penilaian (rubrik)
10. Aturan akademik & checklist akhir

*Sains Data ITERA | Minggu 13 | 2*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 1. Tujuan Project
Mahasiswa mampu menerapkan seluruh praktik MLOps yang telah dipelajari pada satu studi kasus nyata:
* **Eksperimen & pelacakan** - mengelola eksperimen, melacak metrik, membandingkan model (Minggu 6)
* **Persiapan produksi** - quality assurance, pengujian, risiko, keamanan (Minggu 7)
* **Deployment** - mensimulasikan model (deep learning / ML) ke production environment
* **Monitoring & re-development** - mendeteksi penurunan performa lalu melatih ulang model untuk meningkatkan performa
* **Komunikasi** - menjelaskan siklus MLOps dari awal hingga akhir melalui presentasi dan live demo

Fokus penilaian bukan akurasi tertinggi, melainkan proses yang reproducible, otomatis, teruji, dan dapat dipantau.

*Sains Data ITERA | Minggu 13 | 3*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 2. Ketentuan Umum

| Aspek | Ketentuan |
| :--- | :--- |
| Bentuk | Project kelompok, 3-4 mahasiswa per kelompok |
| Topik | Bebas, berupa masalah klasifikasi, regresi, NLP, atau computer vision |
| Model | Minimal satu model ML / deep learning yang dilatih sendiri (bukan hanya memanggil API pihak ketiga) |
| Data | Dataset publik (Kaggle, UCI, Hugging Face, data.go.id, dll.) atau data sendiri yang sah digunakan |
| Ukuran data | Cukup untuk dilatih ulang dalam < 15 menit di laptop/Colab (agar live demo memungkinkan) |
| Repositori | Satu repositori GitHub per kelompok, dosen diundang sebagai collaborator bila private |
| Bahasa | Kode dan README boleh bahasa Indonesia atau Inggris, konsisten |

Satu topik hanya boleh diambil satu kelompok. Topik didaftarkan pada proposal (Milestone 1).

*Sains Data ITERA | Minggu 13 | 4*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 3. Kriteria Project: Gambaran Besar
Project harus mencakup seluruh siklus berikut, dan setiap tahap harus dapat ditunjukkan bukti/artefaknya:

Data $\rightarrow$ Eksperimen (tracking) $\rightarrow$ Registry (versi) $\rightarrow$ Serving (Docker) $\rightarrow$ Monitoring (drift/kinerja) $\rightarrow$ Re-development / retraining (dipicu data baru atau drift)

| No | Komponen wajib | Bukti minimal |
| :--- | :--- | :--- |
| K1 | Data & versioning | Data dilacak DVC, ada validasi data |
| K2 | Experiment tracking | $\ge 10$ run MLflow/wandb.ai, $\ge 3$ algoritma/konfigurasi |
| K3 | Model registry | Model terdaftar dengan alias champion / challenger |
| K4 | Serving & containerisasi | REST API dalam Docker, endpoint /predict dan /health |
| K5 | CI/CD & pengujian | GitHub Actions menjalankan lint + test setiap push |
| K6 | Monitoring | Laporan drift data dan kinerja model |
| K7 | Re-development | Model v2 yang lebih baik dari v1, terdokumentasi |

*Sains Data ITERA | Minggu 13 | 5*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### K1-K2: Data, Versioning & Experiment Tracking

**K1. Data & Versioning**
* Dataset (atau sampelnya) dilacak dengan DVC: `data/raw.dvc`, remote boleh Google Drive/lokal
* Split tetap (train/val/test) dengan `random_state` tercatat; hash/versi data dicatat di MLflow
* Validasi data sebelum training: skema kolom, tipe, rentang nilai, nilai hilang (pandera / Great Expectations / assert manual)
* Simulasikan data batch baru (mis. 20% data ditahan sebagai "data bulan depan") untuk K6-K7

**K2. Experiment Tracking**
* Minimal 10 run di MLflow/wandb.ai, mencakup $\ge 3$ algoritma atau arsitektur (termasuk baseline)
* Setiap run mencatat: parameter, metrik (train & val), versi data, git commit, artefak (plot, confusion matrix)
* Minimal satu hyperparameter tuning (Optuna/grid) dengan nested runs
* Pemilihan model terbaik dijelaskan dengan metrik yang relevan dengan masalah (bukan hanya akurasi)

*Sains Data ITERA | Minggu 13 | 6*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### K3-K4: Model Registry, Serving & Containerisasi

**K3. Model Registry**
* Model terbaik didaftarkan ke MLflow/Weights & Biases (W&B) Model Registry
* Gunakan alias (`champion`, `challenger`), bukan nomor versi yang di-hard-code
* Aplikasi serving memuat model melalui alias: `models:/<nama>@champion`

**K4. Serving & Containerisasi**
* REST API dengan FastAPI (atau Flask), minimal endpoint:
  * `GET /health` $\rightarrow$ status layanan dan versi model yang aktif
  * `POST /predict` $\rightarrow$ menerima input JSON tervalidasi (Pydantic), mengembalikan prediksi
* Seluruh layanan dikemas dalam Docker; `docker compose up` cukup untuk menjalankan API (dan MLflow bila perlu)
* Setiap permintaan prediksi dicatat (input, output, waktu, versi model) untuk kebutuhan monitoring
* Opsional (nilai tambah): UI sederhana dengan Streamlit/Gradio, deploy ke cloud gratis

*Sains Data ITERA | Minggu 13 | 7*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### K5: CI/CD & Pengujian (Quality Assurance)
GitHub Actions wajib berjalan pada setiap push / pull request, minimal berisi:

| Tahap CI | Isi minimal |
| :--- | :--- |
| Lint | flake8 atau ruff lolos tanpa error |
| Unit test | pytest untuk fungsi preprocessing dan fungsi validasi data |
| Model test | Uji perilaku model: bentuk output, rentang probabilitas, metrik ambang minimum pada data uji kecil |
| API test | TestClient FastAPI: /health 200, /predict menolak input tidak valid (422) |
| Build | docker build berhasil |

* Badge status CI ditampilkan di README
* Nilai tambah: CD otomatis (push image ke Docker Hub / GHCR), continuous training terjadwal

Ingat materi Minggu 7: model yang tidak diuji tidak siap produksi, sekalipun akurasinya tinggi.

*Sains Data ITERA | Minggu 13 | 8*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### K6-K7: Monitoring & Re-development

**K6. Monitoring**
* Bandingkan data referensi (training) dengan data produksi (log prediksi / batch baru)
* Buat laporan data drift dan kinerja model dengan Evidently (atau uji statistik manual: KS-test, PSI)
* Tetapkan aturan pemicu yang jelas, misalnya: "retraining jika PSI > 0,2 atau F1 turun > 5 poin"
* Nilai tambah: dashboard Prometheus + Grafana, atau notifikasi otomatis

**K7. Re-development (Retraining)**
* Jalankan siklus ulang: data baru $\rightarrow$ retrain $\rightarrow$ evaluasi $\rightarrow$ bandingkan v1 (champion) vs v2 (challenger)
* v2 dipromosikan menjadi champion hanya jika lolos kriteria yang ditetapkan di awal
* API memuat model baru tanpa mengubah kode (cukup ganti alias / restart container)
* Dokumentasikan perbandingan v1 vs v2 dalam tabel metrik dan tautan run MLflow

*Sains Data ITERA | Minggu 13 | 9*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 4. Tools yang Harus Digunakan

| Kategori | Wajib | Alternatif yang diizinkan |
| :--- | :--- | :--- |
| Bahasa & lingkungan | Python $\ge 3.10$, requirements.txt / pyproject.toml | conda environment.yml |
| Version control kode | Git + GitHub | |
| Version control data | DVC | Git LFS (dengan alasan) |
| Experiment tracking & registry | MLflow/Weights & Biases (W&B) | |
| Tuning | Optuna | GridSearchCV / Ray Tune |
| Serving API | FastAPI | Flask, BentoML |
| Containerisasi | Docker + Docker Compose | Podman |
| CI/CD | GitHub Actions | GitLab CI |
| Testing & lint | pytest, flake8 / ruff | |
| Monitoring | Evidently | Prometheus + Grafana, uji statistik manual |
| Framework model | Bebas | scikit-learn, PyTorch, TensorFlow/Keras, XGBoost |

Penggunaan tool di luar daftar diperbolehkan jika fungsinya setara dan dijelaskan alasannya di laporan.

*Sains Data ITERA | Minggu 13 | 10*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 5. Struktur Repositori yang Disarankan

```text
mlops-kelompok-XX/
├── .github/workflows/ci.yml
├── data/
│   └── raw.dvc
├── src/
│   ├── data/       # load, validasi, split
│   ├── features/   # preprocessing
│   ├── models/     # train, evaluate, register
│   └── monitoring/ # drift report
├── api/
│   ├── main.py     # FastAPI
│   └── schemas.py  # Pydantic
├── tests/
├── reports/        # laporan drift, gambar
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml        # pipeline
├── requirements.txt
├── MODEL_CARD.md
└── README.md
```

*Sains Data ITERA | Minggu 13 | 11*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### Dokumentasi Wajib

**Isi wajib README**
* Deskripsi masalah & dataset
* Diagram arsitektur pipeline
* Cara menjalankan dari nol (`git clone` $\rightarrow$ `dvc pull` $\rightarrow$ `docker compose up`)
* Tautan/screenshot MLflow
* Hasil v1 vs v2
* Pembagian tugas anggota

**MODEL_CARD.md**
* Tujuan & batas penggunaan model
* Data latih, metrik, keterbatasan, risiko bias

*Sains Data ITERA | Minggu 13 | 12*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### Alur Kerja Tim (Git)
* Gunakan branch per fitur (`feat/api`, `feat/monitoring`) dan pull request ke `main`
* Setiap PR wajib lolos CI sebelum di-merge
* Minimal satu PR di-review oleh anggota lain
* Riwayat commit menjadi bukti kontribusi individu: hindari satu orang mengunggah seluruh kode di akhir
* Gunakan GitHub Issues / Projects untuk membagi tugas

Repositori dengan 1–2 commit besar di hari terakhir akan mengurangi nilai kontribusi individu.

*Sains Data ITERA | Minggu 13 | 13*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 6. Tahapan & Jadwal

| Milestone | Waktu | Luaran |
| :--- | :--- | :--- |
| Proposal M1 | Minggu 13 | Kelompok, topik, dataset, metrik keberhasilan, rencana arsitektur (maks. 2 halaman) |
| M2 Progress | Minggu 14 | K1-K4 berjalan: data ter-versi, run MLflow, model di registry, API di Docker |
| M3 Final | Minggu 15 | K1-K7 lengkap, laporan, slide, video demo, presentasi & live demo |

**Isi proposal (M1):**
1. Nama kelompok & anggota (NIM)
2. Rumusan masalah dan pengguna model
3. Dataset (sumber, ukuran, lisensi) dan rencana simulasi data baru
4. Metrik evaluasi utama + ambang minimum untuk promosi model
5. Rencana arsitektur pipeline (diagram sederhana)

*Sains Data ITERA | Minggu 13 | 14*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 7. Pengumpulan Project

| No | Berkas | Ketentuan |
| :--- | :--- | :--- |
| 1 | Tautan repositori GitHub | Buat tag/release v1.0 sebagai versi final; commit setelah batas waktu tidak dinilai |
| 2 | Laporan teknis (PDF) | Maks. 10 halaman: masalah, data, arsitektur, eksperimen, deployment, monitoring, v1 vs v2, refleksi |
| 3 | Slide presentasi (PDF) | 10-15 slide |
| 4 | Video demo | 5-7 menit, unggah YouTube (unlisted) / Google Drive, tautkan di README |
| 5 | Lembar kontribusi | Tabel peran dan persentase kontribusi tiap anggota, ditandatangani semua anggota |

**Penamaan berkas:** `MLOPS_Kel<XX>_<JudulSingkat>_<Jenis>.pdf`  
contoh: `MLOPS_Kel03_ChurnPrediction_Laporan.pdf`

**Cara kumpul:** satu perwakilan kelompok mengunggah berkas 2–5 dan tautan repositori ke Tautan pengumpulan yang diumumkan dosen.

**Keterlambatan:** pengurangan 10 poin per hari, maksimal 3 hari; setelah itu dinilai 0.

*Sains Data ITERA | Minggu 13 | 15*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 8. Presentasi & Live Demo (Minggu 15)
**Durasi:** 15 menit presentasi + demo, 5–10 menit tanya jawab. Semua anggota wajib berbicara.

**Skenario live demo wajib (siklus MLOps lengkap):**
1. Tunjukkan UI MLflow: run, perbandingan metrik, model champion di registry
2. Panggil `POST /predict` pada API yang berjalan di Docker
3. Masukkan batch data baru $\rightarrow$ tampilkan laporan drift / penurunan kinerja
4. Jalankan retraining $\rightarrow$ model v2 tercatat di MLflow sebagai challenger
5. Promosikan v2 $\rightarrow$ API melayani model baru, dibuktikan lewat `/health`
6. Tunjukkan CI GitHub Actions yang hijau pada commit terakhir

Siapkan rekaman (video) untuk kelompok yang tidak tampil.

*Sains Data ITERA | Minggu 13 | 16*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 9. Kriteria Penilaian: Bobot

| No | Komponen | Bobot | Yang dinilai |
| :--- | :--- | :--- | :--- |
| 1 | Proposal & perumusan masalah (M1) | 5% | Masalah jelas, metrik dan ambang promosi terukur |
| 2 | Data & versioning (K1) | 10% | DVC, split tetap, validasi data, simulasi data baru |
| 3 | Experiment tracking & registry (K2-K3) | 15% | $\ge 10$ run, $\ge 3$ algoritma, tuning, alias registry |
| 4 | Serving & containerisasi (K4) | 15% | API berfungsi, validasi input, Docker berjalan dari nol |
| 5 | CI/CD & pengujian (K5) | 15% | Workflow hijau, cakupan test data/model/API |
| 6 | Monitoring & re-development (K6-K7) | 15% | Laporan drift, aturan pemicu, v1 vs v2, promosi model |
| 7 | Reproducibility & dokumentasi | 10% | README dapat diikuti dari nol, MODEL_CARD, laporan teknis |
| 8 | Presentasi & live demo | 15% | Alur jelas, demo siklus lengkap berhasil, menjawab pertanyaan |
| | **Total** | **100%** | |

**Nilai individu** = Nilai kelompok $\times$ faktor kontribusi (0,6-1,0), berdasarkan: riwayat commit/PR, lembar kontribusi, dan jawaban pada sesi tanya jawab.

**Bonus (maks. +10 poin):** deploy ke cloud, CD otomatis, continuous training terjadwal, dashboard Prometheus/Grafana, UI Streamlit/Gradio.

*Sains Data ITERA | Minggu 13 | 17*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### Rubrik Penilaian per Komponen

| Komponen | Sangat Baik (85-100) | Baik (70-84) | Cukup (55-69) | Kurang (< 55) |
| :--- | :--- | :--- | :--- | :--- |
| Data & versioning | DVC + pipeline dvc.yaml, validasi otomatis, data baru tersimulasi | DVC dan validasi ada, belum otomatis | Data ter-versi tanpa validasi | Data tidak ter-versi |
| Tracking & registry | $\ge 10$ run lengkap, tuning nested, alias dipakai serving | Run lengkap, registry tanpa alias | < 10 run atau logging tidak lengkap | Tidak memakai MLflow |
| Serving & Docker | API + validasi + logging, docker compose up langsung jalan | API jalan di Docker, validasi minim | API jalan tanpa Docker | API tidak berjalan |
| CI/CD & testing | Lint, unit, model, API test, build Docker; semua hijau | CI hijau, test sebagian | CI ada tetapi gagal/minim | Tidak ada CI |
| Monitoring & re-dev | Drift + kinerja, aturan pemicu, v2 dipromosikan berdasar kriteria | Drift report + retrain, perbandingan kurang jelas | Hanya drift report atau hanya retrain | Tidak ada |
| Reproducibility & dok. | Dosen dapat menjalankan dari nol tanpa bertanya | Perlu sedikit perbaikan | Langkah banyak yang hilang | Tidak dapat dijalankan |
| Presentasi & demo | 6 langkah demo berhasil, semua anggota menguasai | Demo sebagian besar berhasil | Demo memakai rekaman saja | Tidak ada demo |

*Sains Data ITERA | Minggu 13 | 18*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### 10. Aturan Akademik
* Kode dari tutorial/dokumentasi/AI assistant boleh digunakan dengan syarat:
  * sumber dicantumkan di README/laporan,
  * setiap anggota mampu menjelaskan kode tersebut saat tanya jawab
* Plagiarisme antarkelompok atau menyalin repositori orang lain tanpa atribusi: nilai project 0
* Dataset harus sah digunakan; cantumkan sumber dan lisensinya
* Jangan pernah meng-commit kredensial (API key, token, password); gunakan `.env` + `.gitignore` atau GitHub Secrets
* Anggota yang tidak berkontribusi dapat dikeluarkan dari kelompok atas kesepakatan anggota dan dosen

*Sains Data ITERA | Minggu 13 | 19*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### Checklist Sebelum Mengumpulkan

| | Item |
| :---: | :--- |
| $\square$ | `git clone` $\rightarrow$ `dvc pull` $\rightarrow$ `docker compose up` berjalan di komputer anggota lain |
| $\square$ | MLflow memuat $\ge 10$ run dan model champion di registry |
| $\square$ | `GET /health` menampilkan versi model yang aktif |
| $\square$ | GitHub Actions hijau pada commit terakhir; badge tampil di README |
| $\square$ | Laporan drift tersimpan di `reports/` |
| $\square$ | Tabel perbandingan v1 vs v2 ada di README dan laporan |
| $\square$ | Tidak ada kredensial atau data besar di dalam Git |
| $\square$ | Release v1.0 sudah dibuat sebelum batas waktu |
| $\square$ | Laporan, slide, video, dan lembar kontribusi diberi nama sesuai format |

*Sains Data ITERA | Minggu 13 | 20*

---

## MLOps - Project Akhir: Ketentuan, Tools, Pengumpulan & Penilaian
### Referensi
1. Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). Machine Learning Operations (MLOps): Overview, Definition, and Architecture. IEEE Access, 11, 31866-31879.
2. Google Cloud. MLOps: Continuous delivery and automation pipelines in machine learning. cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
3. ml-ops.org. MLOps Principles. ml-ops.org/content/mlops-principles
4. Breck, E., Cai, S., Nielsen, E., Salib, M., & Sculley, D. (2017). The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction. IEEE Big Data.
5. Mitchell, M. dkk. (2019). Model Cards for Model Reporting. FAT* 2019.
6. Dokumentasi resmi: MLflow (mlflow.org/docs), DVC (dvc.org/doc), FastAPI (fastapi.tiangolo.com), Docker (docs.docker.com), GitHub Actions (docs.github.com/actions), Evidently (docs.evidentlyai.com).
7. Materi MLOps Minggu 6 (Model Experimentation & Tracking) dan Minggu 7 (Preparing for Production).

*Sains Data ITERA | Minggu 13 | 21*

---

# Selamat Mengerjakan
Pertanyaan seputar project dapat disampaikan saat kelas atau melalui WA

Machine Learning Operations (MLOps) — Minggu 13