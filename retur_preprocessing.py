"""Modul preprocessing untuk proyek prediksi pengajuan retur pesanan e-commerce.

Berisi transformer yang dipakai di dalam Pipeline scikit-learn sehingga ikut
tersimpan bersama model (.joblib) dan dapat dipakai ulang di aplikasi Streamlit.

- DataCleaner : aturan tetap (tidak belajar dari data) untuk merapikan kategori,
                mengubah placeholder dan nilai tidak wajar menjadi NaN, memperbaiki
                format ("Oct-49", "5 months", "<1", ">20"), dan membuang kolom
                ID, leakage (return_reason), serta kolom yang tidak relevan.
- IQRCapper   : capping outlier dengan batas IQR yang dipelajari dari data latih.
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin

TARGET = "return_requested"

# Kolom yang dibuang beserta alasannya (lihat bagian EDA di notebook)
DROP_COLUMNS = {
    "order_id": "ID unik pesanan, tidak membawa informasi prediktif",
    "return_reason": "DATA LEAKAGE: alasan retur hanya ada setelah retur diajukan",
    "product_certification": "95% kosong",
    "origin_zone_code": "kode dengan kardinalitas sangat tinggi (>10 ribu nilai unik) dan 40% kosong",
    "order_date": "tanggal transaksi; tingkat retur datar antar bulan/hari sehingga tidak relevan",
}

PLACEHOLDERS = {"?", "-", "tidak diisi", "", "nan", "none", "null", "na", "n/a"}

NUMERIC_COLS = [
    "product_weight_kg",
    "account_age_months",
    "promised_delivery_days",
    "warehouse_processing_hours",
    "customer_rating",
    "delivery_attempts",
    "survey_satisfaction_score",
    "order_amount_hike_pct",
    "support_contact_count",
    "locker_distance_km",
    "estimated_monthly_spend_usd",
]
# Kolom numerik kontinu dengan ekor panjang -> outlier di-capping (IQR, dipelajari dari data latih)
CAP_COLS = [
    "product_weight_kg",
    "warehouse_processing_hours",
    "locker_distance_km",
    "estimated_monthly_spend_usd",
]
ORDINAL_CATEGORIES = {
    "order_priority": ["low", "normal", "high", "urgent"],
    "package_size": ["small", "medium", "large", "oversized"],
    "order_value_band": ["10-49", "50-99", "100-499", "500-999", "1000+"],
}
ORDINAL_COLS = list(ORDINAL_CATEGORIES)
NOMINAL_COLS = [
    "customer_city",
    "customer_segment",
    "delivery_status",
    "product_category",
    "payment_method",
    "shipping_method",
    "preferred_contact_channel",
]
FEATURES = NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS

# Rentang logis tiap kolom numerik; nilai di luar rentang dianggap tidak wajar -> NaN
VALID_RANGES = {
    "product_weight_kg": (0.0, 1000.0),
    "account_age_months": (0, 600),
    "promised_delivery_days": (0, 60),
    "warehouse_processing_hours": (0.0, 200.0),
    "customer_rating": (1, 5),
    "delivery_attempts": (1, 10),
    "survey_satisfaction_score": (0.0, 10.0),
    "order_amount_hike_pct": (0.0, 100.0),
    "support_contact_count": (0, 100),
    "locker_distance_km": (0.0, 500.0),
    "estimated_monthly_spend_usd": (0.0, 100000.0),
}


def _clean_text(series):
    """Trim spasi, samakan huruf kecil, dan ubah placeholder menjadi NaN."""
    s = series.astype("object")
    mask = s.isna()
    s = s.astype(str).str.strip().str.lower()
    s = s.where(~s.isin(PLACEHOLDERS), np.nan)
    s[mask] = np.nan
    return s


def _parse_account_age(value):
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    if v in PLACEHOLDERS:
        return np.nan
    if v.startswith("<"):
        return 0.0  # "<1" bulan -> 0
    if v.startswith(">"):
        num = re.findall(r"\d+(?:\.\d+)?", v)
        return float(num[0]) + 1 if num else np.nan  # ">20" -> 21
    num = re.findall(r"\d+(?:\.\d+)?", v)
    return float(num[0]) if num else np.nan


class DataCleaner(BaseEstimator, TransformerMixin):
    """Pembersihan berbasis aturan (tidak mempelajari statistik apa pun dari data).

    - membuang kolom ID / leakage / tidak relevan
    - menyeragamkan penulisan kategori (spasi, huruf besar-kecil)
    - placeholder ("?", "-", "tidak diisi") -> NaN
    - memperbaiki format: "Oct-49" -> "10-49", "5 months" -> 5, "<1" -> 0, ">20" -> 21
    - nilai di luar rentang logis (mis. rating 999, jam proses negatif) -> NaN
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        out = pd.DataFrame(index=X.index)
        for col in NUMERIC_COLS:
            raw = X[col] if col in X else pd.Series(np.nan, index=X.index)
            if col == "account_age_months":
                vals = raw.map(_parse_account_age)
            else:
                vals = pd.to_numeric(_clean_text(raw), errors="coerce")
            lo, hi = VALID_RANGES[col]
            vals = vals.where((vals >= lo) & (vals <= hi), np.nan)
            out[col] = vals.astype(float)
        for col in ORDINAL_COLS + NOMINAL_COLS:
            raw = X[col] if col in X else pd.Series(np.nan, index=X.index)
            s = _clean_text(raw)
            if col == "order_value_band":
                s = s.replace({"oct-49": "10-49"})  # efek auto-format tanggal Excel
            out[col] = s
        return out[FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES, dtype=object)


class IQRCapper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Capping outlier dengan batas Q1 - k*IQR dan Q3 + k*IQR yang dipelajari dari data latih."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)
