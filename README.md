# Capstone Project Bimbingan Karir Data Science
## Prediksi Pengajuan Retur Pesanan E-Commerce

| | |
|---|---|
| **Nama** | Anggoro Wisnu Aji Prabowo |
| **NIM** | A12.2023.07068 |
| **Program Studi** | Sistem Informasi |
| **Universitas** | Universitas Dian Nuswantoro |

## Luaran Proyek

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wisnuaji2424-lab/Capstone_BK_DS_Anggoro-Wisnu-Aji-Prabowo_A12.2023.07068/blob/main/Capstone_Prediksi_Retur.ipynb)


| Luaran | Tautan |
|---|---|
| Aplikasi Streamlit | _(https://nama-aplikasi.streamlit.app)_ |
| Notebook Google Colab | [Buka di Colab](https://colab.research.google.com/github/wisnuaji2424-lab/Capstone_BK_DS_Anggoro-Wisnu-Aji-Prabowo_A12.2023.07068/blob/main/Capstone_Prediksi_Retur.ipynb) |
| Video Presentasi | _(isi setelah unggah ke YouTube)_ |

## Dataset

- **Sumber:** BK_DS_Ecommerce_Return.csv (Kaggle: BK DS Ecommerce Return), disalin di `data/`
- **Ukuran:** 25.000 baris, 27 kolom
- **Target:** `return_requested` (1 = pesanan diajukan retur, 0 = tidak), rasio kelas 75 : 25

## Alur Pengerjaan

1. **EDA dan audit kualitas data:** missing value (termasuk placeholder `?`, `-`, `tidak diisi`), 5.842 baris duplikat dengan `order_id` berbeda, penulisan kategori tidak konsisten, nilai tidak wajar (rating 999, jam proses negatif), format rusak (`Oct-49`, `5 months`), distribusi target, dan heatmap korelasi.
2. **Direct Modeling:** semua kolom dipakai dengan encoding dan imputasi minimal.
3. **Modeling dengan Preprocessing:** hapus duplikat, buang kolom leakage dan tidak relevan, lalu `Pipeline` berisi pembersihan, imputasi, capping outlier IQR, scaling, encoding, dan SMOTE yang hanya berjalan pada data latih.
4. **Hyperparameter Tuning:** `RandomizedSearchCV` dengan Stratified 5-Fold dan skor F1.
5. **Perbandingan dan analisis 9 model** beserta feature importance.
6. **Deployment** model terbaik ke Streamlit Cloud. Aplikasi menerima data satu pesanan dan menampilkan peluang retur, tingkat risiko, dan faktor yang perlu diperhatikan.

**Model:** Logistic Regression (konvensional), Random Forest (ensemble bagging), dan VotingClassifier Logistic Regression + KNN + Decision Tree (ensemble voting).

## Fitur Aplikasi Streamlit

| Menu | Isi |
|---|---|
| Prediksi Retur | Form satu pesanan (pelanggan, pesanan, pengiriman, kepuasan), peluang retur, tingkat risiko, faktor yang perlu diperhatikan, dan saran |
| Random Forest | Cara kerja model, alur pipeline, dan hyperparameter hasil tuning |
| F1-score | Kartu metrik, confusion matrix, dan perbandingan F1 9 model |
| Data latih / Data uji | Pembagian data, distribusi kelas, efek SMOTE, dan kolom yang dibuang |
| Faktor utama | Simulasi perubahan peluang retur untuk 4 faktor paling berpengaruh |

## Hasil

F1-score kelas retur pada data uji:

| Model | Direct | Preprocessing | Tuning |
|---|---|---|---|
| Logistic Regression | 0,8211 | 0,6890 | 0,6997 |
| Random Forest | 0,9244 | 0,6835 | **0,7095** |
| Voting (LR+KNN+DT) | 0,7541 | 0,6745 | 0,6893 |

- Skor Direct tinggi karena **data leakage** dari `return_reason` (alasan retur baru ada setelah retur diajukan) dan karena 37,3% baris uji punya kembaran persis di data latih. Skor ini tidak dipakai untuk memilih model.
- **Model terbaik: Random Forest hasil tuning** dengan F1 0,7095, precision 0,7155, recall 0,7035, dan accuracy 0,8559.
- **Faktor paling berpengaruh:** jumlah kontak ke layanan pelanggan, kenaikan nilai pesanan, skor kepuasan survei, dan rating pelanggan.

## Struktur Repository

```
.
├── .streamlit/config.toml          # tema aplikasi Streamlit
├── data/
│   └── BK_DS_Ecommerce_Return.csv  # dataset
├── model/
│   ├── model_retur_terbaik.joblib  # pipeline lengkap model terbaik
│   └── model_metadata.json         # metrik, pilihan input, feature importance
├── Capstone_Prediksi_Retur.ipynb   # notebook lengkap (EDA sampai penyimpanan model)
├── app.py                          # aplikasi Streamlit (prediksi satu pesanan)
├── retur_preprocessing.py          # transformer pembersihan data (dipakai pipeline dan app)
├── train_model.py                  # script pelatihan ulang tanpa notebook
├── requirements.txt                # library untuk aplikasi / Streamlit Cloud
├── requirements-train.txt          # library untuk pelatihan
└── README.md
```

## Cara Menjalankan

**Notebook (Google Colab):** buka tautan Colab di atas, lalu Runtime → Run all. Dataset dibaca langsung dari folder `data/` repositori ini; jika gagal, notebook mencoba Kaggle atau meminta Anda mengunggah file CSV.

**Script pelatihan:**
```bash
pip install -r requirements-train.txt
python train_model.py
```

**Aplikasi Streamlit di komputer sendiri:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Deploy ke Streamlit Cloud:** buka https://share.streamlit.io, pilih **Create app**, pilih repository ini, branch `main`, main file `app.py`, lalu di **Advanced settings** pilih **Python 3.13** dan klik **Deploy**.

> File model hanya bisa dimuat dengan versi scikit-learn dan imbalanced-learn yang sama dengan saat model disimpan. Jika model dilatih ulang di lingkungan lain (mis. Colab), ganti isi folder `model/` dan sesuaikan versi di `requirements.txt` dengan versi lingkungan tersebut.
