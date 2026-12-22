"""Aplikasi Streamlit: Prediksi Pengajuan Retur Pesanan E-Commerce.

Capstone Project Bimbingan Karir Data Science
Anggoro Wisnu Aji Prabowo (A12.2023.07068), Sistem Informasi UDINUS
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

import retur_preprocessing  # noqa: F401  (wajib diimpor agar pipeline .joblib bisa dimuat)
from retur_preprocessing import FEATURES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model_retur_terbaik.joblib")
META_PATH = os.path.join(BASE_DIR, "model", "model_metadata.json")

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


model = load_model()
meta = load_metadata()
num_info = meta["numeric_info"]
cat_opts = meta["categorical_options"]

# (label, kelompok, penjelasan singkat)
FEATURE_INFO = {
    "customer_segment": ("Segmen pelanggan", "Pelanggan", "Jenis pelanggan."),
    "customer_city": ("Kota pelanggan", "Pelanggan", "Kota tempat pelanggan berada."),
    "account_age_months": ("Usia akun (bulan)", "Pelanggan", "0 = kurang dari 1 bulan, 21 = lebih dari 20 bulan."),
    "estimated_monthly_spend_usd": ("Belanja bulanan (USD)", "Pelanggan", "Perkiraan pengeluaran belanja per bulan."),
    "preferred_contact_channel": ("Saluran kontak favorit", "Pelanggan", "Saluran komunikasi pilihan pelanggan."),
    "product_category": ("Kategori produk", "Pesanan", "Kategori produk yang dipesan."),
    "order_value_band": ("Rentang nilai pesanan (USD)", "Pesanan", "Kelompok nilai pesanan."),
    "order_priority": ("Prioritas pesanan", "Pesanan", "Tingkat prioritas pesanan."),
    "payment_method": ("Metode pembayaran", "Pesanan", "Cara pelanggan membayar."),
    "order_amount_hike_pct": ("Kenaikan nilai pesanan (%)", "Pesanan", "Persentase kenaikan nilai pesanan."),
    "product_weight_kg": ("Berat produk (kg)", "Pesanan", "Berat produk."),
    "package_size": ("Ukuran paket", "Pesanan", "Ukuran paket pesanan."),
    "shipping_method": ("Metode pengiriman", "Pengiriman", "Layanan pengiriman yang dipakai."),
    "delivery_status": ("Status pengiriman", "Pengiriman", "Status pengiriman saat ini."),
    "promised_delivery_days": ("Janji lama kirim (hari)", "Pengiriman", "Estimasi lama pengiriman yang dijanjikan."),
    "warehouse_processing_hours": ("Lama proses gudang (jam)", "Pengiriman", "Lama pesanan diproses di gudang."),
    "delivery_attempts": ("Percobaan pengiriman", "Pengiriman", "Berapa kali kurir mencoba mengantar."),
    "locker_distance_km": ("Jarak ke loker (km)", "Pengiriman", "Jarak pelanggan ke loker pengambilan."),
    "support_contact_count": ("Kontak ke layanan pelanggan", "Kepuasan", "Berapa kali pelanggan menghubungi layanan pelanggan."),
    "customer_rating": ("Rating pelanggan", "Kepuasan", "Penilaian pelanggan terhadap pesanan (1–5)."),
    "survey_satisfaction_score": ("Skor kepuasan survei", "Kepuasan", "Skor kepuasan dari survei (0–10)."),
}
GROUPS = [("Pelanggan", "👤"), ("Pesanan", "🛒"), ("Pengiriman", "🚚"), ("Kepuasan", "⭐")]
INT_COLS = {"account_age_months", "promised_delivery_days", "delivery_attempts", "support_contact_count"}
DEFAULT_CATS = {"customer_segment": "consumer", "delivery_status": "delivered", "order_priority": "normal",
                "package_size": "medium", "shipping_method": "standard", "payment_method": "credit card",
                "order_value_band": "100-499"}

# Contoh input untuk demo
PRESETS = {
    "Risiko rendah": {"support_contact_count": 0, "customer_rating": 5, "survey_satisfaction_score": 8.5,
                      "order_amount_hike_pct": 21.0, "delivery_status": "delivered"},
    "Risiko tinggi": {"support_contact_count": 5, "customer_rating": 1, "survey_satisfaction_score": 2.5,
                      "order_amount_hike_pct": 12.0, "delivery_status": "delayed"},
}


def default_value(col):
    if col in cat_opts:
        values = [o["value"] for o in cat_opts[col]]
        d = DEFAULT_CATS.get(col, values[0])
        return d if d in values else values[0]
    med = num_info[col]["median"]
    if col in INT_COLS or col == "customer_rating":
        return int(round(med))
    return float(round(med, 2))


for col in FEATURES:
    st.session_state.setdefault(col, default_value(col))


def apply_preset(name):
    for col in FEATURES:
        st.session_state[col] = default_value(col)
    for col, val in PRESETS[name].items():
        st.session_state[col] = val


def feature_input(col):
    label, _, help_text = FEATURE_INFO[col]
    if col in cat_opts:
        opts = cat_opts[col]
        labels = {o["value"]: o["label"] for o in opts}
        return st.selectbox(label, [o["value"] for o in opts], format_func=lambda v: labels.get(v, v),
                            help=help_text, key=col)
    info = num_info[col]
    if col == "customer_rating":
        return st.select_slider(label, options=[1, 2, 3, 4, 5], help=help_text, key=col)
    if col == "survey_satisfaction_score":
        return st.slider(label, 0.0, 10.0, step=0.1, help=help_text, key=col)
    if col in INT_COLS:
        return st.number_input(label, min_value=int(info["min"]), max_value=int(max(info["max"], info["min"] + 1)),
                               step=1, help=help_text, key=col)
    return st.number_input(label, min_value=float(info["min"]), max_value=float(info["max"]), step=0.1,
                           help=help_text, key=col)


# ---------------- Sidebar
with st.sidebar:
    st.markdown("### 📦 Prediksi Retur")
    st.write(f"Model: **{meta['best_model']}** (hasil tuning)")
    m = meta["test_metrics"]
    c1, c2 = st.columns(2)
    c1.metric("F1-score", f"{m['F1-score']:.3f}")
    c2.metric("Accuracy", f"{m['Accuracy']:.3f}")
    st.caption("Metrik pada data uji.")
    st.divider()
    st.markdown("**Coba contoh pesanan**")
    for name in PRESETS:
        st.button(name, on_click=apply_preset, args=(name,), width="stretch")
    st.divider()
    st.caption("Anggoro Wisnu Aji Prabowo · A12.2023.07068\nCapstone Bimbingan Karir Data Science")

# ---------------- Header
st.title("Prediksi Pengajuan Retur Pesanan")
st.write("Isi data pesanan di bawah, lalu tekan **Prediksi** untuk melihat seberapa besar peluang pesanan itu diajukan retur.")

# ---------------- Form
with st.form("form_prediksi"):
    cols = st.columns(4, gap="medium")
    inputs = {}
    for area, (group, icon) in zip(cols, GROUPS):
        with area:
            st.markdown(f"#### {icon} {group}")
            for feat in [f for f in FEATURES if FEATURE_INFO[f][1] == group]:
                inputs[feat] = feature_input(feat)
    submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

# ---------------- Hasil
if submitted:
    row = pd.DataFrame([inputs])[FEATURES]
    pred = int(model.predict(row)[0])
    p = float(model.predict_proba(row)[0, 1])
    level, color = ("Tinggi", "#d62728") if p >= 0.6 else (("Sedang", "#ff7f0e") if p >= 0.4 else ("Rendah", "#2ca02c"))

    st.divider()
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        verdict = "Berpotensi <b>diretur</b>" if pred == 1 else "Diprediksi <b>tidak diretur</b>"
        card = (
            f'<div style="border-radius:14px;padding:22px;background:{color}14;border:1px solid {color}55">'
            f'<div style="font-size:15px;opacity:.75">Peluang retur</div>'
            f'<div style="font-size:52px;font-weight:700;color:{color};line-height:1.1">{p:.0%}</div>'
            f'<div style="font-size:18px;margin-top:6px">{verdict} · risiko <b>{level}</b></div>'
            '</div>'
        )
        st.markdown(card, unsafe_allow_html=True)
        st.progress(min(max(p, 0.0), 1.0))
        st.caption("Pesanan diprediksi retur jika peluangnya 50% atau lebih.")
    with right:
        st.markdown("**Faktor yang perlu diperhatikan**")
        notes = []
        if inputs["support_contact_count"] >= 3:
            notes.append(f"🔴 Pelanggan sudah {inputs['support_contact_count']} kali menghubungi layanan pelanggan.")
        if inputs["customer_rating"] <= 2:
            notes.append("🔴 Rating pelanggan rendah (2 atau kurang).")
        if inputs["survey_satisfaction_score"] < 5:
            notes.append("🟠 Skor kepuasan survei di bawah 5.")
        if inputs["order_amount_hike_pct"] < 14:
            notes.append("🟠 Kenaikan nilai pesanan rendah (di bawah 14%).")
        if inputs["delivery_status"] == "delayed":
            notes.append("🟠 Pengiriman terlambat.")
        if not notes:
            notes.append("🟢 Tidak ada faktor risiko utama yang menonjol.")
        for n in notes:
            st.write(n)
        if pred == 1:
            st.info("Saran: hubungi pelanggan lebih awal dan selesaikan keluhannya sebelum berujung retur.")
        st.caption("Empat faktor paling berpengaruh pada model: jumlah kontak ke layanan pelanggan, kenaikan nilai "
                   "pesanan, skor kepuasan survei, dan rating pelanggan.")
