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
    page_title="FashionVision - Klasifikasi Pakaian AI",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. FUNGSI HELPER GAMBAR & MODEL
# ==========================================
def get_base64_image(filename):
    """Mencari gambar di folder static/img, static/, atau root agar selalu muncul."""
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

def preprocess_image(image: Image.Image, target_size=(224, 224)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    # Normalisasi MobileNetV2 (-1 hingga 1) atau rescale 1./255 sesuai training
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    return img_array

# ==========================================
# 3. CUSTOM CSS (UI/UX FASHIONVISION)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

.stApp {
    background-color: #FAF6F5;
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #2B1E22;
}

/* Sembunyikan header bawaan Streamlit */
header[data-testid="stHeader"] {
    background: transparent;
}

.brand-logo {
    font-family: 'Playfair Display', serif;
    font-size: 1.75rem;
    font-weight: 800;
    color: #3D1824;
    margin-bottom: 1.5rem;
}

.badge-ai {
    display: inline-block;
    background-color: #F3E3E6;
    color: #9A2A48;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    padding: 6px 14px;
    border-radius: 999px;
    margin-bottom: 1rem;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.6rem;
    font-weight: 800;
    line-height: 1.1;
    color: #3D1824;
    margin-bottom: 1.2rem;
}

.hero-desc {
    font-size: 1.05rem;
    line-height: 1.65;
    color: #5C4B50;
    max-width: 480px;
    margin-bottom: 2rem;
}

.section-label {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #8C2743;
    margin-bottom: 0.8rem;
    text-transform: uppercase;
}

.cat-grid {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}

.cat-card {
    background: #FFFFFF;
    border: 1px solid #EFE3E5;
    border-radius: 14px;
    padding: 12px 14px;
    text-align: center;
    width: 88px;
    box-shadow: 0 4px 14px rgba(61, 24, 36, 0.04);
}

.cat-card img {
    width: 34px;
    height: 34px;
    object-fit: contain;
    margin-bottom: 6px;
}

.cat-card span {
    display: block;
    font-size: 0.78rem;
    font-weight: 600;
    color: #3D1824;
}

/* Tombol Utama */
div.stButton > button {
    background: linear-gradient(135deg, #9A2A48 0%, #751C34 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 999px;
    padding: 0.65rem 1.8rem;
    font-weight: 600;
    font-size: 0.95rem;
    box-shadow: 0 8px 20px rgba(154, 42, 72, 0.25);
    transition: all 0.2s ease;
    width: 100%;
}

div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 24px rgba(154, 42, 72, 0.35);
    color: #FFFFFF;
}

/* Kartu Hasil Prediksi */
.result-card {
    background: #FFFFFF;
    border: 1px solid #EFE3E5;
    border-radius: 20px;
    padding: 24px;
    margin-top: 16px;
    box-shadow: 0 10px 30px rgba(61, 24, 36, 0.06);
}

.result-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.75rem;
    font-weight: 800;
    color: #8C2743;
    margin: 0;
}

.result-sub {
    font-size: 0.95rem;
    color: #6E5D62;
    margin-top: 4px;
    margin-bottom: 18px;
}

.bar-row {
    display: grid;
    grid-template-columns: 120px 1fr 56px;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    color: #3D1824;
}

.bar-bg {
    background-color: #F3E6E8;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
}

.bar-fill {
    background: linear-gradient(90deg, #9A2A48 0%, #C84B6B 100%);
    height: 100%;
    border-radius: 999px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. MEMUAT MODEL & DATA KATEGORI
# ==========================================
try:
    model, class_names = load_ai_model()
except Exception as e:
    st.error(f"Gagal memuat model atau class_names.json: {e}")
    st.stop()

categories_info = [
    ("Kaos", "kaos.png"),
    ("Kemeja", "kemeja.png"),
    ("Celana", "celana.png"),
    ("Rok", "rok.png"),
    ("Dress", "dress.png"),
]

# Susun kartu kategori tanpa spasi awal (anti code-block)
cat_cards_html = '<div class="cat-grid">'
for label, icon_file in categories_info:
    b64 = get_base64_image(icon_file)
    if b64:
        img_tag = f'<img src="data:image/png;base64,{b64}" alt="{label}">'
    else:
        img_tag = '<div style="font-size:1.5rem;margin-bottom:4px;">👕</div>'
    cat_cards_html += f'<div class="cat-card">{img_tag}<span>{label}</span></div>'
cat_cards_html += '</div>'

# ==========================================
# 5. LAYOUT UTAMA (2 KOLOM)
# ==========================================
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="brand-logo">FashionVision</div>', unsafe_allow_html=True)
    st.markdown('<div class="badge-ai">✦ AI-POWERED CLASSIFICATION</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Discover<br>Every Style.</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-desc">Kenali berbagai jenis pakaian dengan teknologi Artificial Intelligence. '
        'Cukup unggah foto atau gunakan kamera, dan biarkan AI menganalisis pakaian secara otomatis.</p>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-label">EXPLORE CATEGORIES</div>', unsafe_allow_html=True)
    st.markdown(cat_cards_html, unsafe_allow_html=True)

with col_right:
    tab_upload, tab_cam = st.tabs(["📁 Unggah Foto", "📷 Ambil Foto Kamera"])

    uploaded_image = None

    with tab_upload:
        file_up = st.file_uploader(
            "Pilih gambar pakaian",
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
        st.image(uploaded_image, caption="Pratinjau Gambar", use_container_width=True)

        if st.button("✦ Klasifikasikan Pakaian →"):
            with st.spinner("Menganalisis pakaian..."):
                processed = preprocess_image(uploaded_image)
                preds = model.predict(processed, verbose=0)[0]

                # Urutkan dari probabilitas tertinggi ke terendah
                sorted_indices = np.argsort(preds)[::-1]
                top_idx = sorted_indices[0]
                top_label = class_names[top_idx]
                top_conf = float(preds[top_idx]) * 100

                # Susun batang persentase satu baris tanpa indentasi (fix bug code block)
                bars_html = ""
                for idx in sorted_indices:
                    lbl = class_names[idx]
                    prob = float(preds[idx]) * 100
                    bars_html += (
                        f'<div class="bar-row">'
                        f'<span>{lbl}</span>'
                        f'<div class="bar-bg"><div class="bar-fill" style="width:{prob:.1f}%;"></div></div>'
                        f'<b style="text-align:right;">{prob:.1f}%</b>'
                        f'</div>'
                    )

                result_html = (
                    f'<div class="result-card">'
                    f'<h3 class="result-title">{top_label}</h3>'
                    f'<p class="result-sub">Keyakinan {top_conf:.1f}%</p>'
                    f'{bars_html}'
                    f'</div>'
                )
                st.markdown(result_html, unsafe_allow_html=True)
