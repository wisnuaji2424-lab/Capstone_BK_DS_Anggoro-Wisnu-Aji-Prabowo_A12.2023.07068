# Model

| File | Isi |
|---|---|
| `model_retur_terbaik.joblib` | Pipeline lengkap model terbaik: pembersihan data → imputasi, capping outlier, scaling, encoding → SMOTE (hanya saat latih) → Random Forest hasil tuning |
| `model_metadata.json` | Metrik data uji, hyperparameter terbaik, pilihan input form, tabel 9 model, dan permutation importance |

**Performa pada data uji:** F1 0,7095 · precision 0,7155 · recall 0,7035 · accuracy 0,8559.

File model hanya bisa dimuat dengan versi scikit-learn dan imbalanced-learn yang tercantum di `requirements.txt`.
