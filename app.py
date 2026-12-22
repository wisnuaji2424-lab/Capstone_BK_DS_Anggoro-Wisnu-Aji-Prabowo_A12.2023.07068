"""Aplikasi Streamlit: Prediksi Pengajuan Retur Pesanan E-Commerce.

Capstone Project Bimbingan Karir Data Science
Anggoro Wisnu Aji Prabowo (A12.2023.07068), Sistem Informasi UDINUS

Halaman (menu sidebar):
- Prediksi Retur : form satu pesanan, peluang retur, tingkat risiko, faktor, dan saran
- Random Forest  : cara kerja model, alur pipeline, hyperparameter hasil tuning
- F1-score       : metrik, confusion matrix, dan perbandingan 9 model
- Data latih/uji : pembagian data, distribusi kelas, efek SMOTE
- Faktor utama   : simulasi peluang retur untuk 4 faktor paling berpengaruh

Jalankan lokal: streamlit run app.py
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

/* tombol menu sidebar */
div[class*="st-key-nav_"] button, div[class*="st-key-nav_"] [data-testid^="stBaseButton"] {
  background:transparent !important; border:none !important; box-shadow:none !important; color:#3b3d38 !important;
  justify-content:flex-start !important; text-align:left !important; padding:7px 10px !important; min-height:38px !important;
  border-radius:10px !important; transition: background .15s ease, transform .1s ease; }
div[class*="st-key-nav_"] button p { font-size:14px !important; text-align:left !important; }
div[class*="st-key-nav_"] button:hover { background:#ebebe6 !important; transform:translateX(2px); }
div[class*="st-key-nav_"] button:active { transform:scale(.98); }
div[class*="st-key-nav_"] { margin-bottom:-10px; }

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
st.session_state.setdefault("page", "prediksi")
for col in FEATURES:  # jaga nilai input tetap tersimpan saat pindah halaman
    st.session_state[col] = st.session_state[col]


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


# ------------------------------------------------------------------ sidebar (menu bisa diklik)
FACTORS = [("support_contact_count", "☎️", "Kontak ke layanan"), ("order_amount_hike_pct", "📈", "Kenaikan nilai pesanan"),
           ("survey_satisfaction_score", "😊", "Kepuasan survei"), ("customer_rating", "⭐", "Rating pelanggan")]


def go(page):
    st.session_state["page"] = page


def nav(page, label):
    st.button(label, key=f"nav_{page}", on_click=go, args=(page,), width="stretch")


with st.sidebar:
    st.markdown('<div class="rs-brand"><span class="logo">R</span>ReturSense</div>'
                '<div class="rs-section">Prediksi</div>', unsafe_allow_html=True)
    nav("prediksi", "📦  **Prediksi Retur**")
    st.markdown('<div class="rs-section">Model</div>', unsafe_allow_html=True)
    nav("model", f"🌲  {meta['best_model']}  :gray-background[tuning]")
    nav("performa", f"🎯  F1-score  :gray-background[{metrics['F1-score']:.3f}]")
    nav("data_latih", f"🧪  Data latih  :gray-background[{meta['n_train']:,}]")
    nav("data_uji", f"🧾  Data uji  :gray-background[{meta['n_test']:,}]")
    st.markdown('<div class="rs-section">Faktor utama</div>', unsafe_allow_html=True)
    for i, (feat, icon, name) in enumerate(FACTORS, start=1):
        nav(f"faktor_{feat}", f"{icon}  {name}  :gray-background[{i}]")
    st.markdown('<div class="rs-foot">Anggoro Wisnu Aji Prabowo<br>A12.2023.07068<br>'
                'Capstone Bimbingan Karir Data Science</div>', unsafe_allow_html=True)

page = st.session_state["page"]
st.markdown(f"""<style>
div.st-key-nav_{page} button {{ background:#a6e38c !important; color:#16300c !important; }}
div.st-key-nav_{page} button p {{ font-weight:600 !important; }}
</style>""", unsafe_allow_html=True)

def page_prediksi():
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


# ------------------------------------------------------------------ halaman lain
import altair as alt  # noqa: E402

PERM = {f: v for f, v in meta["permutation_importance"]}
SPLIT = {"latih": {"Tidak retur": 11494, "Retur": 3832, "smote": 11494},
         "uji": {"Tidak retur": 2874, "Retur": 958}}
FACTOR_TEXT = {
    "support_contact_count": ("Jumlah kontak pelanggan ke layanan pelanggan selama proses pesanan.",
                              "Faktor paling dominan. Di data, pesanan tanpa kontak hanya sekitar 6% yang diretur, "
                              "sedangkan pesanan dengan 5 kontak atau lebih diretur 88% atau lebih."),
    "order_amount_hike_pct": ("Persentase kenaikan nilai pesanan.",
                              "Makin kecil kenaikannya, makin sering diretur: 20% pesanan dengan kenaikan terendah "
                              "diretur sekitar 48%, sedangkan 20% dengan kenaikan tertinggi hanya sekitar 7%."),
    "survey_satisfaction_score": ("Skor kepuasan pelanggan dari survei, skala 0–10.",
                                  "Makin rendah kepuasan, makin sering diretur: 20% skor terendah diretur sekitar 50%, "
                                  "20% skor tertinggi hanya sekitar 7%."),
    "customer_rating": ("Rating pelanggan terhadap pesanan, skala 1–5.",
                        "Rating 1–2 diretur sekitar 33–37%, sedangkan rating 4–5 hanya sekitar 15%."),
}
WHATIF_RANGE = {"support_contact_count": [float(v) for v in range(0, 11)],
                "order_amount_hike_pct": [11 + 0.5 * i for i in range(39)],
                "survey_satisfaction_score": [0.25 * i for i in range(41)],
                "customer_rating": [1.0, 2.0, 3.0, 4.0, 5.0]}


def header(title, sub):
    st.markdown(f'<p class="rs-title">{title}</p><p class="rs-sub">{sub}</p>', unsafe_allow_html=True)


def kpi(items):
    cells = "".join(f'<div class="item"><div class="ico">{i}</div><div><div class="lbl">{l}</div>'
                    f'<div class="val">{v}</div></div></div>' for i, l, v in items)
    st.markdown(f'<div class="rs-kpi">{cells}</div>', unsafe_allow_html=True)
    st.write("")


def card(title, inner):
    st.markdown(f'<div class="rs-card"><h4>{title}</h4>{inner}</div>', unsafe_allow_html=True)


def rows(pairs):
    return "".join(f'<div class="rs-row"><span>{a}</span><b>{b}</b></div>' for a, b in pairs)


def page_model():
    header(f"Model: {meta['best_model']}", "Model terbaik dari 9 model, dipilih berdasarkan F1-score tertinggi pada data uji.")
    kpi([("🌲", "Jenis model", "Ensemble bagging"), ("⚙️", "Skenario", "Tuning <span class='rs-badge green'>terbaik</span>"),
         ("🎯", "F1-score", f"{metrics['F1-score']:.3f}"), ("✅", "Accuracy", f"{metrics['Accuracy']:.1%}")])
    c1, c2 = st.columns([1.1, 1], gap="small")
    with c1:
        card("Cara kerja Random Forest",
             "<div style='font-size:13.5px;color:#4a4c47;line-height:1.6'>Random Forest membuat ratusan pohon keputusan. "
             "Setiap pohon belajar dari sampel data acak dan sebagian fitur acak, lalu semua pohon memberi suara. "
             "Peluang retur adalah proporsi pohon yang menebak <b>retur</b>. Cara ini membuat model stabil dan bisa "
             "menangkap pola yang tidak lurus, misalnya lonjakan retur mulai 3 kontak ke layanan.</div>")
        st.write("")
        steps = ["Pembersihan data", "Imputasi", "Capping outlier", "Scaling", "Encoding", "SMOTE (latih saja)", "Random Forest"]
        chips = " → ".join(f"<span class='rs-badge gray' style='font-size:12px;padding:4px 10px;margin:3px 0'>{x}</span>" for x in steps)
        card("Alur pipeline yang tersimpan", f"<div style='line-height:2.2'>{chips}</div>")
    with c2:
        nice = {"model__n_estimators": "Jumlah pohon", "model__max_depth": "Kedalaman maksimum",
                "model__min_samples_split": "Min. sampel untuk membelah", "model__min_samples_leaf": "Min. sampel per daun",
                "model__max_features": "Fitur per pembelahan", "smote__sampling_strategy": "Rasio SMOTE"}
        bp = meta.get("best_params", {})
        card("Hyperparameter hasil tuning", rows([(nice.get(k, k), v) for k, v in bp.items()]) +
             "<div style='font-size:12px;color:#8a8c86;margin-top:8px'>RandomizedSearchCV, Stratified 5-Fold, skor F1.</div>")


def page_performa():
    header("Performa Model", "Hasil evaluasi pada data uji yang tidak pernah dilihat model saat latihan.")
    kpi([("🎯", "F1-score", f"{metrics['F1-score']:.3f}"), ("🔎", "Recall", f"{metrics['Recall']:.3f}"),
         ("📌", "Precision", f"{metrics['Precision']:.3f}"), ("✅", "Accuracy", f"{metrics['Accuracy']:.3f}")])
    pos, neg = SPLIT["uji"]["Retur"], SPLIT["uji"]["Tidak retur"]
    tp = round(metrics["Recall"] * pos); fn = pos - tp
    fp = round(tp / metrics["Precision"]) - tp; tn = neg - fp
    c1, c2 = st.columns([1, 1.6], gap="small")
    with c1:
        cell = lambda v, l, bg: (f"<div style='background:{bg};border-radius:12px;padding:14px;text-align:center'>"
                                 f"<div style='font-size:24px;font-weight:700'>{v:,}</div><div style='font-size:12px;color:#55574f'>{l}</div></div>")
        grid = ("<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px'>"
                + cell(tn, "Tidak retur, tertebak benar", "#e8f6e1") + cell(fp, "Normal, ditandai retur", "#fff4dc")
                + cell(fn, "Retur, terlewat", "#fdecec") + cell(tp, "Retur, terdeteksi", "#e8f6e1") + "</div>")
        card("Confusion matrix (data uji)", grid +
             f"<div style='font-size:12.5px;color:#55574f;margin-top:10px'>{tp:,} dari {pos:,} pesanan retur berhasil terdeteksi.</div>")
    with c2:
        comp = pd.DataFrame(meta["comparison"])
        chart = (alt.Chart(comp).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Skenario:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("F1-score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Skenario:N", scale=alt.Scale(range=["#c9c9c2", "#a6e38c", "#1d1f1c"]), legend=None),
            column=alt.Column("Model:N", title=None),
            tooltip=["Model", "Skenario", alt.Tooltip("F1-score:Q", format=".4f")]).properties(width=150, height=210))
        with st.container(key="perf_chart"):
            st.markdown("<h4 style='font-size:14px;margin:0'>F1-score 9 model</h4>", unsafe_allow_html=True)
            st.altair_chart(chart)
            st.caption("Skor Direct tinggi karena data leakage (return_reason) dan duplikat, sehingga tidak dipakai untuk memilih model.")


def page_data(which):
    d = SPLIT[which]
    total = d["Tidak retur"] + d["Retur"]
    if which == "latih":
        header("Data Latih", "80% data setelah duplikat dihapus, dipakai untuk melatih dan men-tuning model.")
    else:
        header("Data Uji", "20% data setelah duplikat dihapus, hanya dipakai untuk menilai model di akhir.")
    kpi([("🧾", "Jumlah pesanan", f"{total:,}"), ("📦", "Retur", f"{d['Retur']:,} <small>({d['Retur']/total:.0%})</small>"),
         ("✅", "Tidak retur", f"{d['Tidak retur']:,}"), ("🔀", "Split", "Stratified · random_state 42")])
    dist = pd.DataFrame({"Kelas": ["Tidak retur", "Retur"], "Jumlah": [d["Tidak retur"], d["Retur"]], "Tahap": "Asli"})
    if which == "latih":
        dist = pd.concat([dist, pd.DataFrame({"Kelas": ["Tidak retur", "Retur"], "Jumlah": [d["Tidak retur"], d["smote"]],
                                              "Tahap": "Setelah SMOTE"})])
    c1, c2 = st.columns([1.3, 1], gap="small")
    with c1:
        ch = (alt.Chart(dist).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Tahap:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Kelas:N",
            y=alt.Y("Jumlah:Q", title=None),
            color=alt.Color("Kelas:N", scale=alt.Scale(domain=["Tidak retur", "Retur"], range=["#c9c9c2", "#d92d20"])),
            tooltip=["Tahap", "Kelas", "Jumlah"]).properties(height=260))
        with st.container(key="data_chart"):
            st.markdown("<h4 style='font-size:14px;margin:0'>Distribusi kelas</h4>", unsafe_allow_html=True)
            st.altair_chart(ch, width="stretch")
            if which == "latih":
                st.caption("SMOTE menambah contoh retur sintetis hanya di data latih agar model tidak condong ke kelas mayoritas.")
            else:
                st.caption("Data uji tidak diubah (tetap 75 : 25) agar penilaian mencerminkan kondisi nyata.")
    with c2:
        card("Asal data", rows([("Data mentah", "25.000 pesanan"), ("Duplikat dihapus", "5.842 baris"),
                                ("Data bersih", "19.158 pesanan"), ("Data latih (80%)", f"{SPLIT['latih']['Tidak retur'] + SPLIT['latih']['Retur']:,}"),
                                ("Data uji (20%)", f"{SPLIT['uji']['Tidak retur'] + SPLIT['uji']['Retur']:,}")]))
        st.write("")
        card("Kolom yang tidak dipakai", rows([(f"<code>{k}</code>", "") for k in retur_preprocessing.DROP_COLUMNS]) +
             "<div style='font-size:12px;color:#8a8c86;margin-top:8px'>ID, data leakage (return_reason), terlalu banyak kosong, "
             "atau tidak berpola terhadap retur.</div>")


def page_faktor(feat):
    idx = [f for f, _, _ in FACTORS].index(feat)
    _, icon, name = FACTORS[idx]
    desc, pola = FACTOR_TEXT[feat]
    header(f"{icon} {name}", desc)
    kpi([("🏅", "Peringkat pengaruh", f"#{idx + 1} <small>dari {len(FEATURES)} fitur</small>"),
         ("📉", "Penurunan F1 jika diacak", f"{PERM.get(feat, 0):.3f}"),
         ("✏️", "Nilai di form saat ini", f"{st.session_state[feat]}")])
    base = {c: st.session_state[c] for c in FEATURES}
    grid = pd.DataFrame([dict(base, **{feat: v}) for v in WHATIF_RANGE[feat]])[FEATURES]
    probs = model.predict_proba(grid)[:, 1]
    df = pd.DataFrame({"nilai": WHATIF_RANGE[feat], "peluang": probs})
    cur = pd.DataFrame({"nilai": [float(st.session_state[feat])],
                        "peluang": [float(model.predict_proba(pd.DataFrame([base])[FEATURES])[0, 1])]})
    line = alt.Chart(df).mark_line(color="#1d1f1c", strokeWidth=2.5, interpolate="monotone").encode(
        x=alt.X("nilai:Q", title=name), y=alt.Y("peluang:Q", title="Peluang retur", axis=alt.Axis(format="%"),
                                                 scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("nilai:Q", title=name), alt.Tooltip("peluang:Q", format=".0%", title="Peluang")])
    area = alt.Chart(df).mark_area(color="#a6e38c", opacity=.35, interpolate="monotone").encode(x="nilai:Q", y="peluang:Q")
    rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[5, 4], color="#d92d20").encode(y="y:Q")
    dot = alt.Chart(cur).mark_point(size=160, filled=True, color="#d92d20").encode(x="nilai:Q", y="peluang:Q")
    c1, c2 = st.columns([1.6, 1], gap="small")
    with c1:
        with st.container(key="whatif_chart"):
            st.markdown("<h4 style='font-size:14px;margin:0'>Simulasi: bagaimana peluang retur berubah?</h4>", unsafe_allow_html=True)
            st.altair_chart((area + line + rule + dot).properties(height=300), width="stretch")
            st.caption("Hanya fitur ini yang diubah; fitur lain memakai nilai di form Prediksi. Titik merah = nilai sekarang, "
                       "garis putus-putus = ambang 50%.")
    with c2:
        card("Pola di data", f"<div style='font-size:13.5px;color:#4a4c47;line-height:1.6'>{pola}</div>")
        st.write("")
        st.button("Ubah nilai di form Prediksi →", on_click=go, args=("prediksi",), key="back_to_form", width="stretch")


st.markdown("""<style>
div[class*="st-key-perf_chart"], div[class*="st-key-data_chart"], div[class*="st-key-whatif_chart"] {
  background:#ffffff; border:1px solid #e6e6e1; border-radius:16px; padding:16px 18px; }
.st-key-back_to_form button { background:#1d1f1c !important; color:#fff !important; border-radius:10px !important; border:none !important; }
</style>""", unsafe_allow_html=True)

if page == "prediksi":
    page_prediksi()
elif page == "model":
    page_model()
elif page == "performa":
    page_performa()
elif page == "data_latih":
    page_data("latih")
elif page == "data_uji":
    page_data("uji")
elif page.startswith("faktor_"):
    page_faktor(page.replace("faktor_", "", 1))
