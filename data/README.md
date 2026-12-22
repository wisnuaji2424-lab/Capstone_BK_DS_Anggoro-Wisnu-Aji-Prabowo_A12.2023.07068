# Dataset

`BK_DS_Ecommerce_Return.csv` adalah dataset Capstone Project Bimbingan Karir Data Science (Kaggle: BK DS Ecommerce Return).

- **Ukuran:** 25.000 pesanan, 27 kolom
- **Target:** `return_requested` (1 = pesanan diajukan retur, 0 = tidak), rasio kelas 75 : 25
- **Catatan kualitas data:** 5.842 baris duplikat dengan `order_id` berbeda, placeholder `?`, `-`, `tidak diisi`, penulisan kategori tidak konsisten, nilai tidak wajar, dan kolom leakage `return_reason`. Semua ditangani di notebook dan di `retur_preprocessing.py`.

Notebook membaca file ini langsung dari repositori, sehingga Colab tidak perlu mengunggah dataset secara manual.
