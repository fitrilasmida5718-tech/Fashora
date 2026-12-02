import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import base64
import os

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="FashionVision - Klasifikasi Pakaian",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. FUNGSI HELPER GAMBAR & MODEL (PERTAHANKAN LOGIC HOSTING)
# ==========================================
def get_base64_image(filename):
    possible_paths = [
        os.path.join("static", "img", filename),
        os.path.join("static", filename),
        filename
    ]
    for path in possible_paths:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()
    return ""

@st.cache_resource
def load_ai_model():
    model = tf.keras.models.load_model("model_pakaian.keras")
    with open("class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names

def preprocess_image(image: Image.Image):
    input_shape = model.input_shape
    h = input_shape[1] if input_shape[1] else 224
    w = input_shape[2] if input_shape[2] else 224

    image = image.convert("RGB")
    image = image.resize((w, h))
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ==========================================
# 3. CUSTOM CSS (DESAIN ASLI SEBELUM HOSTING)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;0,800;1,700;1,800&display=swap');

:root {
    --ink: #231a1f;
    --muted: #6b5b62;
    --crim: #8c1d40;
    --tint: #f4dfe5;
    --line: #d99aab;
    --card: #ffffff;
}

.stApp {
    color: var(--ink);
    font-family: "DM Sans", system-ui, sans-serif;
    background:
        radial-gradient(circle at 0 0, #f1dde2 0, transparent 40%),
        radial-gradient(circle at 100% 100%, #efd9df 0, transparent 40%),
        #faf6f4;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1180px !important;
    padding-top: 2rem !important;
    padding-bottom: 2.5rem !important;
}

/* Header Brand (Logo + FASHORA) */
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 36px;
}

.brand img {
    height: 70px;
    width: auto;
    display: block;
}

.brand span {
    font-family: "Playfair Display", Georgia, serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--ink);
}

.brand span b {
    color: var(--crim);
    font-weight: 700;
}

/* Hero Kiri */
.hero-title {
    font-family: "Playfair Display", Georgia, serif;
    font-size: clamp(3rem, 5.5vw, 4.8rem);
    line-height: 1.02;
    margin: 8px 0 20px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
}

.hero-title em {
    color: var(--crim);
    font-style: italic;
    font-weight: 800;
}

.lead {
    color: var(--muted);
    line-height: 1.8;
    font-size: 1.02rem;
    max-width: 34em;
    margin: 0 0 30px;
}

.eyebrow {
    color: var(--crim);
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    margin: 0 0 14px;
    text-transform: uppercase;
}

.cats {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
}

.cat {
    width: 90px;
    height: 100px;
    background: var(--card);
    border: 1px solid #ecdde1;
    border-radius: 16px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--ink);
}

.cat img {
    width: 50px;
    height: 50px;
    object-fit: contain;
}

.cat.kemeja img {
    width: 66px;
    height: 66px;
}

/* Panel Kanan (Kartu Putih Rounded 28px) */
div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div:nth-child(2) > div[data-testid="stVerticalBlock"] {
    background: var(--card);
    border-radius: 28px;
    padding: 28px;
    box-shadow: 0 24px 60px rgba(140, 29, 64, 0.10);
}

/* Styling Area Upload & Kamera agar selaras dengan dropzone dashed */
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed var(--line) !important;
    border-radius: 20px !important;
    background-color: #fdf6f7 !important;
    padding: 24px !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background-color: #f9e9ed !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: "DM Sans", sans-serif !important;
    font-weight: 600 !important;
    color: var(--muted) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--crim) !important;
}

/* Tombol Utama Gradasi Asli */
div.stButton > button {
    margin-top: 12px;
    width: 100%;
    padding: 16px 24px;
    border: 0;
    border-radius: 99px;
    color: #fff;
    font-family: "DM Sans", sans-serif;
    font-weight: 700;
    font-size: 1rem;
    cursor: pointer;
    background: linear-gradient(135deg, #c9738c, #8c1d40);
    box-shadow: 0 10px 24px rgba(140, 29, 64, 0.25);
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(140, 29, 64, 0.35);
    color: #fff;
}

/* Hasil Prediksi */
.hasil-box {
    margin-top: 22px;
    padding-top: 20px;
    border-top: 1px solid #f0e3e6;
}

.top-label {
    font-family: "Playfair Display", Georgia, serif;
    font-size: 2.3rem;
    font-weight: 800;
    margin: 0;
    color: var(--crim);
    line-height: 1.1;
}

.conf-text {
    color: var(--muted);
    margin: 4px 0 16px;
    font-size: 0.95rem;
}

.bar-row {
    display: grid;
    grid-template-columns: 110px 1fr 56px;
    gap: 10px;
    align-items: center;
    margin: 10px 0;
    font-size: 0.92rem;
    color: var(--ink);
}

.bar-track {
    height: 10px;
    background: #f1e4e8;
    border-radius: 99px;
    overflow: hidden;
}

.bar-fill {
    display: block;
    height: 100%;
    background: var(--crim);
    border-radius: 99px;
}

/* How It Works & Footer */
.how {
    margin-top: 48px;
    background: rgba(255, 255, 255, 0.7);
    border: 1px solid #f0e3e6;
    border-radius: 24px;
    padding: 28px 20px;
    text-align: center;
}

.how h2 {
    font-family: "Playfair Display", Georgia, serif;
    margin: 0 0 20px;
    color: var(--crim);
    font-size: 1.5rem;
    font-weight: 700;
}

.steps {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
}

.step-num {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    background: var(--tint);
    color: var(--crim);
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 10px;
}

.steps p {
    margin: 0;
    color: var(--muted);
    font-size: 0.9rem;
}

.foot {
    text-align: center;
    color: var(--muted);
    font-size: 0.85rem;
    margin-top: 30px;
}

.foot b {
    color: var(--crim);
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. MEMUAT MODEL & GAMBAR ASET
# ==========================================
try:
    model, class_names = load_ai_model()
except Exception as e:
    st.error(f"Gagal memuat model atau class_names.json: {e}")
    st.stop()

logo_b64 = get_base64_image("logo.png")
logo_img_tag = f'<img src="data:image/png;base64,{logo_b64}" alt="Logo">' if logo_b64 else ""

categories_info = [
    ("Kaos", "kaos.png", ""),
    ("Kemeja", "kemeja.png", "kemeja"),
    ("Dress", "dress.png", ""),
    ("Celana", "celana.png", ""),
    ("Rok", "rok.png", ""),
]

cats_html = '<div class="cats">'
for label, icon_file, extra_cls in categories_info:
    b64 = get_base64_image(icon_file)
    img_tag = f'<img src="data:image/png;base64,{b64}" alt="{label}">' if b64 else ""
    cls_attr = f"cat {extra_cls}".strip()
    cats_html += f'<div class="{cls_attr}">{img_tag}<span>{label}</span></div>'
cats_html += '</div>'

# ==========================================
# 5. HEADER BRAND (LOGO + FASHORA)
# ==========================================
st.markdown(
    f'<header class="brand">{logo_img_tag}<span><b>FASHORA</b></span></header>',
    unsafe_allow_html=True
)

# ==========================================
# 6. HERO SECTION (2 KOLOM SEPERTI AWAL)
# ==========================================
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<h1 class="hero-title">Explore<br><em>Every Outfit.</em></h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="lead">Kenali berbagai jenis pakaian dengan teknologi Artificial Intelligence. '
        'Cukup unggah foto, dan biarkan AI menganalisis pakaian secara otomatis.</p>',
        unsafe_allow_html=True
    )
    st.markdown('<p class="eyebrow">EXPLORE CATEGORIES</p>', unsafe_allow_html=True)
    st.markdown(cats_html, unsafe_allow_html=True)

with col_right:
    tab_upload, tab_cam = st.tabs(["📁 Pilih Gambar", "📷 Ambil Foto"])

    uploaded_image = None

    with tab_upload:
        file_up = st.file_uploader(
            "Pilih atau seret foto ke sini (JPG, PNG, atau WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )
        if file_up is not None:
            uploaded_image = Image.open(file_up)

    with tab_cam:
        cam_up = st.camera_input("Ambil foto pakaian", label_visibility="collapsed")
        if cam_up is not None:
            uploaded_image = Image.open(cam_up)

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Pratinjau gambar", use_container_width=True)

        if st.button("✦ Klasifikasikan Pakaian →"):
            with st.spinner("Menganalisis…"):
                processed = preprocess_image(uploaded_image)
                preds = model.predict(processed, verbose=0)[0]

                if np.max(preds) > 1.0 or np.min(preds) < 0.0:
                    preds = tf.nn.softmax(preds).numpy()

                sorted_indices = np.argsort(preds)[::-1]
                top_idx = sorted_indices[0]
                top_label = class_names[top_idx]
                top_conf = float(preds[top_idx]) * 100

                note = " (kurang yakin, coba foto yang lebih jelas)" if top_conf < 60 else ""

                bars_html = ""
                for idx in sorted_indices:
                    lbl = class_names[idx]
                    prob = float(preds[idx]) * 100
                    bars_html += (
                        f'<div class="bar-row">'
                        f'<span>{lbl}</span>'
                        f'<div class="bar-track"><i class="bar-fill" style="width:{prob:.1f}%;"></i></div>'
                        f'<b style="text-align:right;font-variant-numeric:tabular-nums;">{prob:.1f}%</b>'
                        f'</div>'
                    )

                result_html = (
                    f'<div class="hasil-box">'
                    f'<p class="top-label">{top_label}</p>'
                    f'<p class="conf-text">Keyakinan {top_conf:.1f}%{note}</p>'
                    f'{bars_html}'
                    f'</div>'
                )
                st.markdown(result_html, unsafe_allow_html=True)

# ==========================================
# 7. HOW IT WORKS & FOOTER
# ==========================================
st.markdown(
    '<section class="how">'
    '<h2>How It Works</h2>'
    '<div class="steps">'
    '<div><div class="step-num">01</div><p>Unggah Foto</p></div>'
    '<div><div class="step-num">02</div><p>AI Menganalisis</p></div>'
    '<div><div class="step-num">03</div><p>Lihat Hasil</p></div>'
    '</div>'
    '</section>'
    '<p class="foot">Powered by <b>MobileNetV2</b></p>',
    unsafe_allow_html=True
)
