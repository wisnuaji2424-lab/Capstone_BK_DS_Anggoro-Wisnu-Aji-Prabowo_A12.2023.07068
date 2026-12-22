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

st.set_page_config(page_title="ReturSense · Prediksi Retur", page_icon="📦", layout="wide")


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
metrics = meta["test_metrics"]

# ------------------------------------------------------------------ gaya tampilan
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp, button, input, select, textarea { font-family: 'Inter', sans-serif !important; }
.stApp { background: #f2f2ef; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1320px; }
h1, h2, h3, h4 { color: #1d1f1c; letter-spacing: -0.01em; }

/* sidebar */
[data-testid="stSidebar"] { background: #f7f7f4; border-right: 1px solid #e4e4df; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] { padding-top: 1rem; }
.rs-brand { display:flex; align-items:center; gap:8px; font-weight:700; font-size:18px; color:#1d1f1c; margin:4px 0 22px 4px; }
.rs-brand span.logo { width:26px; height:26px; border-radius:8px; background:#1d1f1c; color:#a6e38c; display:inline-flex; align-items:center; justify-content:center; font-size:14px; }
.rs-section { font-size:12px; color:#8a8c86; margin:16px 0 6px 6px; }
.rs-nav { display:flex; align-items:center; justify-content:space-between; padding:8px 10px; border-radius:10px; color:#3b3d38; font-size:14px; margin-bottom:2px; }
.rs-nav.active { background:#a6e38c; color:#16300c; font-weight:600; }
.rs-nav .count { font-size:11px; background:#e7e7e2; color:#5c5e58; border-radius:6px; padding:1px 7px; }
.rs-foot { font-size:12px; color:#8a8c86; margin-top:28px; line-height:1.6; padding-left:6px; }

/* kartu ringkasan (KPI) */
.rs-kpi { display:flex; background:#ffffff; border:1px solid #e6e6e1; border-radius:16px; padding:16px 6px; box-shadow:0 1px 2px rgba(0,0,0,.03); }
.rs-kpi .item { flex:1; display:flex; gap:12px; align-items:center; padding:0 16px; border-right:1px solid #ecece7; }
.rs-kpi .item:last-child { border-right:none; }
.rs-kpi .ico { width:38px; height:38px; border-radius:50%; background:#f0f0ec; display:flex; align-items:center; justify-content:center; font-size:17px; flex-shrink:0; }
.rs-kpi .lbl { font-size:12.5px; color:#7c7e78; }
.rs-kpi .val { font-size:22px; font-weight:600; color:#1d1f1c; line-height:1.25; }
.rs-kpi .val small { font-size:13px; font-weight:400; color:#7c7e78; }
.rs-badge { display:inline-block; font-size:11px; font-weight:600; border-radius:6px; padding:2px 8px; margin-left:6px; vertical-align:middle; }
.rs-badge.green { background:#e2f5d8; color:#2e6b1d; }
.rs-badge.red { background:#fde3e3; color:#b42318; }
.rs-badge.amber { background:#fff1d1; color:#8a5a00; }
.rs-badge.gray { background:#ececE8; color:#5c5e58; }

/* judul halaman */
.rs-title { font-size:26px; font-weight:700; color:#1d1f1c; margin:0; }
.rs-sub { font-size:14px; color:#7c7e78; margin:2px 0 14px 0; }

/* chip / tombol pil */
.st-key-chips .stButton button, .st-key-chips [data-testid^="stBaseButton"] {
  border-radius:999px !important; border:1px solid #dcdcd6 !important; background:#ffffff !important;
  color:#3b3d38 !important; font-size:13px !important; padding:2px 14px !important; min-height:32px !important; }
.st-key-chips .stButton button:hover { border-color:#1d1f1c !important; }
.st-key-reset .stButton button, .st-key-reset [data-testid^="stBaseButton"] {
  background:#1d1f1c !important; color:#ffffff !important; border-radius:10px !important; border:none !important; }

/* kolom form ala kanban */
div[class*="st-key-col_"] { background:#e9e9e5; border-radius:14px; padding:12px 12px 6px 12px; }
.rs-colhead { display:flex; justify-content:space-between; align-items:center; margin:0 2px 8px 2px; }
.rs-colhead b { font-size:14px; color:#1d1f1c; }
.rs-colhead .n { font-size:11px; background:#d9d9d3; color:#4a4c47; border-radius:6px; padding:1px 7px; margin-left:6px; }
.rs-colhead .hint { font-size:11.5px; color:#8a8c86; }
div[class*="st-key-col_"] [data-testid="stWidgetLabel"] p { font-size:12.5px; color:#55574f; font-weight:500; }
div[class*="st-key-col_"] [data-baseweb="select"] > div, div[class*="st-key-col_"] [data-baseweb="input"] {
  background:#ffffff !important; border-radius:10px !important; border-color:#e2e2dc !important; }
div[class*="st-key-col_"] [data-testid="stElementContainer"] {
  background:#ffffff; border-radius:12px; padding:8px 10px 4px 10px; box-shadow:0 1px 1px rgba(0,0,0,.03); }
div[class*="st-key-col_"] [data-testid="stElementContainer"]:has(.rs-colhead) { background:transparent !important; box-shadow:none !important; padding:0 !important; }

/* tombol prediksi */
.st-key-form_area [data-testid="stFormSubmitButton"] button, .st-key-form_area [data-testid^="stBaseButton-primary"] {
  background:#1d1f1c !important; color:#ffffff !important; border:none !important; border-radius:10px !important;
  height:44px; font-weight:600 !important; }
[data-testid="stForm"] { border:none !important; padding:0 !important; }

/* hasil */
.rs-card { background:#ffffff; border:1px solid #e6e6e1; border-radius:16px; padding:18px 20px; height:100%; box-shadow:0 1px 2px rgba(0,0,0,.03); }
.rs-card h4 { font-size:14px; margin:0 0 10px 0; color:#1d1f1c; }
.rs-big { font-size:48px; font-weight:700; line-height:1.05; }
.rs-bar { height:8px; border-radius:99px; background:#ececE7; overflow:hidden; margin:12px 0 6px 0; }
.rs-bar > div { height:100%; border-radius:99px; }
.rs-note { border-radius:10px; padding:9px 12px; font-size:13px; margin-bottom:8px; display:flex; gap:8px; }
.rs-note.red { background:#fdecec; color:#8f1d14; }
.rs-note.amber { background:#fff4dc; color:#7a5200; }
.rs-note.green { background:#e8f6e1; color:#275c18; }
.rs-row { display:flex; justify-content:space-between; font-size:13.5px; padding:6px 0; border-bottom:1px solid #f0f0ec; color:#4a4c47; }
.rs-row b { color:#1d1f1c; }
.rs-empty { background:#ffffff; border:1px dashed #d6d6d0; border-radius:16px; padding:26px; text-align:center; color:#8a8c86; font-size:14px; }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ data fitur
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
GROUPS = [("Pelanggan", "pelanggan", "profil pembeli"), ("Pesanan", "pesanan", "produk & bayar"),
          ("Pengiriman", "pengiriman", "logistik"), ("Kepuasan", "kepuasan", "faktor utama")]
INT_COLS = {"account_age_months", "promised_delivery_days", "delivery_attempts", "support_contact_count"}
DEFAULT_CATS = {"customer_segment": "consumer", "delivery_status": "delivered", "order_priority": "normal",
                "package_size": "medium", "shipping_method": "standard", "payment_method": "credit card",
                "order_value_band": "100-499"}
PRESETS = {
    "Risiko rendah": {"support_contact_count": 0, "customer_rating": 5, "survey_satisfaction_score": 8.5,
                      "order_amount_hike_pct": 21.0, "delivery_status": "delivered"},
    "Risiko sedang": {"support_contact_count": 2, "customer_rating": 3, "survey_satisfaction_score": 6.5,
                      "order_amount_hike_pct": 15.0, "delivery_status": "delivered"},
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
st.session_state.setdefault("hasil", None)


def reset_form():
    for c in FEATURES:
        st.session_state[c] = default_value(c)
    st.session_state["hasil"] = None


def apply_preset(name):
    reset_form()
    for c, v in PRESETS[name].items():
        st.session_state[c] = v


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


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(
        '<div class="rs-brand"><span class="logo">R</span>ReturSense</div>'
        '<div class="rs-section">Prediksi</div>'
        '<div class="rs-nav active"><span>📦&nbsp; Prediksi Retur</span></div>'
        '<div class="rs-section">Model</div>'
        f'<div class="rs-nav"><span>🌲&nbsp; {meta["best_model"]}</span><span class="count">tuning</span></div>'
        f'<div class="rs-nav"><span>🎯&nbsp; F1-score</span><span class="count">{metrics["F1-score"]:.3f}</span></div>'
        f'<div class="rs-nav"><span>🧪&nbsp; Data latih</span><span class="count">{meta["n_train"]:,}</span></div>'
        f'<div class="rs-nav"><span>🧾&nbsp; Data uji</span><span class="count">{meta["n_test"]:,}</span></div>'
        '<div class="rs-section">Faktor utama</div>'
        '<div class="rs-nav"><span>☎️&nbsp; Kontak ke layanan</span><span class="count">1</span></div>'
        '<div class="rs-nav"><span>📈&nbsp; Kenaikan nilai pesanan</span><span class="count">2</span></div>'
        '<div class="rs-nav"><span>😊&nbsp; Kepuasan survei</span><span class="count">3</span></div>'
        '<div class="rs-nav"><span>⭐&nbsp; Rating pelanggan</span><span class="count">4</span></div>'
        '<div class="rs-foot">Anggoro Wisnu Aji Prabowo<br>A12.2023.07068<br>Capstone Bimbingan Karir Data Science</div>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ header
h1, h2 = st.columns([5, 1.2], vertical_alignment="center")
with h1:
    st.markdown('<p class="rs-title">Prediksi Retur Pesanan</p>'
                '<p class="rs-sub">Isi data satu pesanan, lalu tekan Prediksi untuk melihat peluang pesanan itu diajukan retur.</p>',
                unsafe_allow_html=True)
with h2:
    with st.container(key="reset"):
        st.button("＋  Pesanan baru", on_click=reset_form, width="stretch")

hasil = st.session_state["hasil"]
if hasil is None:
    kpi_pred = ('<div class="val">–</div>', "Belum ada prediksi")
else:
    badge = {"Tinggi": "red", "Sedang": "amber", "Rendah": "green"}[hasil["level"]]
    kpi_pred = (f'<div class="val">{hasil["p"]:.0%} <span class="rs-badge {badge}">{hasil["level"]}</span></div>',
                "Peluang retur pesanan ini")

st.markdown(
    f"""<div class="rs-kpi">
<div class="item"><div class="ico">🎯</div><div><div class="lbl">{kpi_pred[1]}</div>{kpi_pred[0]}</div></div>
<div class="item"><div class="ico">📊</div><div><div class="lbl">F1-score model</div><div class="val">{metrics['F1-score']:.2f} <span class="rs-badge green">terbaik</span></div></div></div>
<div class="item"><div class="ico">🔎</div><div><div class="lbl">Recall (retur terdeteksi)</div><div class="val">{metrics['Recall']:.0%}</div></div></div>
<div class="item"><div class="ico">✅</div><div><div class="lbl">Accuracy</div><div class="val">{metrics['Accuracy']:.0%} <small>data uji</small></div></div></div>
</div>""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ chip contoh
st.write("")
with st.container(key="chips"):
    chip_cols = st.columns([1.1, 1.1, 1.1, 5], gap="small")
    for c, name in zip(chip_cols, PRESETS):
        with c:
            st.button(name, on_click=apply_preset, args=(name,), key=f"chip_{name}", width="stretch")
    with chip_cols[3]:
        st.markdown('<div style="text-align:right;font-size:13px;color:#7c7e78;padding-top:6px">'
                    f'{len(FEATURES)} fitur · 4 kelompok</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ form
with st.container(key="form_area"):
    with st.form("form_prediksi", border=False):
        cols = st.columns(4, gap="small")
        inputs = {}
        for area, (group, gkey, hint) in zip(cols, GROUPS):
            feats = [f for f in FEATURES if FEATURE_INFO[f][1] == group]
            with area:
                with st.container(key=f"col_{gkey}"):
                    st.markdown(f'<div class="rs-colhead"><span><b>{group}</b><span class="n">{len(feats)}</span></span>'
                                f'<span class="hint">{hint}</span></div>', unsafe_allow_html=True)
                    for feat in feats:
                        inputs[feat] = feature_input(feat)
        st.write("")
        _, bcol = st.columns([4, 1.2])
        with bcol:
            submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

if submitted:
    row = pd.DataFrame([inputs])[FEATURES]
    pred = int(model.predict(row)[0])
    p = float(model.predict_proba(row)[0, 1])
    level = "Tinggi" if p >= 0.6 else ("Sedang" if p >= 0.4 else "Rendah")
    st.session_state["hasil"] = {"p": p, "pred": pred, "level": level, "inputs": inputs}
    st.rerun()

# ------------------------------------------------------------------ hasil
st.write("")
hasil = st.session_state["hasil"]
if hasil is None:
    st.markdown('<div class="rs-empty">Hasil prediksi akan muncul di sini setelah Anda menekan <b>Prediksi</b>. '
                'Coba juga tombol contoh di atas form.</div>', unsafe_allow_html=True)
else:
    p, pred, level, x = hasil["p"], hasil["pred"], hasil["level"], hasil["inputs"]
    color = {"Tinggi": "#d92d20", "Sedang": "#e8a317", "Rendah": "#3f9b2a"}[level]
    badge = {"Tinggi": "red", "Sedang": "amber", "Rendah": "green"}[level]
    verdict = "Berpotensi diretur" if pred == 1 else "Diprediksi tidak diretur"

    notes = []
    if x["support_contact_count"] >= 3:
        notes.append(("red", "☎️", f"Pelanggan sudah {x['support_contact_count']} kali menghubungi layanan pelanggan."))
    if x["customer_rating"] <= 2:
        notes.append(("red", "⭐", "Rating pelanggan rendah (2 atau kurang)."))
    if x["survey_satisfaction_score"] < 5:
        notes.append(("amber", "😐", "Skor kepuasan survei di bawah 5."))
    if x["order_amount_hike_pct"] < 14:
        notes.append(("amber", "📉", "Kenaikan nilai pesanan rendah (di bawah 14%)."))
    if x["delivery_status"] == "delayed":
        notes.append(("amber", "🚚", "Pengiriman terlambat."))
    if not notes:
        notes.append(("green", "✅", "Tidak ada faktor risiko utama yang menonjol."))
    saran = ("Hubungi pelanggan lebih awal dan selesaikan keluhannya sebelum berujung retur."
             if pred == 1 else "Tidak perlu tindakan khusus; pantau seperti pesanan biasa.")

    c1, c2, c3 = st.columns([1, 1.25, 1], gap="small")
    with c1:
        st.markdown(
            f'<div class="rs-card"><h4>Hasil prediksi</h4>'
            f'<div class="rs-big" style="color:{color}">{p:.0%}</div>'
            f'<div style="font-size:13px;color:#7c7e78">peluang retur</div>'
            f'<div class="rs-bar"><div style="width:{p*100:.1f}%;background:{color}"></div></div>'
            f'<div style="font-size:15px;font-weight:600;margin-top:10px">{verdict}'
            f'<span class="rs-badge {badge}">risiko {level.lower()}</span></div></div>',
            unsafe_allow_html=True)
    with c2:
        notes_html = "".join(f'<div class="rs-note {k}"><span>{i}</span><span>{t}</span></div>' for k, i, t in notes)
        st.markdown(f'<div class="rs-card"><h4>Faktor yang perlu diperhatikan</h4>{notes_html}</div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown(
            '<div class="rs-card"><h4>Ringkasan pesanan</h4>'
            f'<div class="rs-row"><span>Kontak ke layanan</span><b>{x["support_contact_count"]} kali</b></div>'
            f'<div class="rs-row"><span>Rating pelanggan</span><b>{x["customer_rating"]} / 5</b></div>'
            f'<div class="rs-row"><span>Skor kepuasan survei</span><b>{x["survey_satisfaction_score"]:.1f}</b></div>'
            f'<div class="rs-row"><span>Kenaikan nilai pesanan</span><b>{x["order_amount_hike_pct"]:.1f}%</b></div>'
            f'<div style="font-size:12.5px;color:#55574f;margin-top:10px"><b>Saran:</b> {saran}</div></div>',
            unsafe_allow_html=True)
    st.caption("Pesanan diprediksi retur jika peluangnya 50% atau lebih. Tingkat risiko: rendah < 40%, sedang 40–59%, tinggi ≥ 60%.")
