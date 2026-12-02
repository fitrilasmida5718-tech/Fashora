import base64
import json
import os
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

# Konfigurasi Halaman
st.set_page_config(
    page_title="FashionVision - Klasifikasi Pakaian",
    page_icon="👗",
    layout="wide",
)


def get_img_base64(path):
  if os.path.exists(path):
    with open(path, "rb") as f:
      return f"data:image/png;base64,{base64.b64encode(f.read()).decode()}"
  return ""


@st.cache_resource
def load_model():
  return tf.keras.models.load_model("model_pakaian.keras")


@st.cache_data
def load_classes():
  with open("class_names.json", "r") as f:
    return json.load(f)


model = load_model()
CLASS_NAMES = load_classes()

st.markdown(
    """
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
  background:
    radial-gradient(circle at 0 0, #f1dde2 0, transparent 40%),
    radial-gradient(circle at 100% 100%, #efd9df 0, transparent 40%),
    #faf6f4 !important;
  color: var(--ink) !important;
  font-family: "DM Sans", system-ui, sans-serif !important;
}

header[data-testid="stHeader"] {
  background: transparent !important;
}
.block-container {
  max-width: 1180px !important;
  padding-top: 2rem !important;
  padding-bottom: 3rem !important;
}

.serif {
  font-family: "Playfair Display", Georgia, serif !important;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 24px;
}
.brand img {
  height: 64px;
  width: auto;
}
.brand span {
  font-size: 1.9rem;
  font-weight: 700;
  color: var(--ink);
}
.brand span b {
  color: var(--crim);
  font-weight: 700;
}

.badge {
  display: inline-block;
  background: var(--tint);
  color: var(--crim);
  font-size: .78rem;
  font-weight: 700;
  letter-spacing: .12em;
  padding: 10px 18px;
  border-radius: 99px;
}
.hero-title {
  font-family: "Playfair Display", Georgia, serif !important;
  font-size: clamp(2.8rem, 5vw, 4.6rem) !important;
  line-height: 1.05 !important;
  margin: 22px 0 18px !important;
  font-weight: 800 !important;
  color: var(--ink) !important;
}
.hero-title em {
  color: var(--crim);
  font-style: italic;
}
.lead {
  color: var(--muted);
  line-height: 1.8;
  font-size: 1rem;
  margin-bottom: 28px;
}
.eyebrow {
  color: var(--crim);
  font-size: .8rem;
  font-weight: 700;
  letter-spacing: .14em;
  margin-bottom: 14px;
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
  font-size: .82rem;
  font-weight: 600;
  color: var(--ink);
  box-shadow: 0 4px 12px rgba(140, 29, 64, 0.04);
}
.cat img {
  width: 48px;
  height: 48px;
  object-fit: contain;
}

div[data-testid="stFileUploader"] {
  background: #fdf6f7;
  border: 2px dashed var(--line);
  border-radius: 20px;
  padding: 16px;
}
div[data-testid="stButton"] > button {
  width: 100%;
  padding: 14px 20px;
  border: 0;
  border-radius: 99px;
  color: #ffffff !important;
  font-weight: 700 !important;
  font-size: 1rem !important;
  background: linear-gradient(135deg, #c9738c, #8c1d40) !important;
  box-shadow: 0 10px 24px rgba(140, 29, 64, .25) !important;
}
div[data-testid="stButton"] > button:hover {
  opacity: 0.92;
}

.hasil-box {
  background: #ffffff;
  border-radius: 24px;
  padding: 24px;
  margin-top: 18px;
  box-shadow: 0 16px 40px rgba(140, 29, 64, .08);
  border: 1px solid #f0e3e6;
}
.top-label {
  font-family: "Playfair Display", Georgia, serif;
  font-size: 2.2rem;
  font-weight: 800;
  margin: 0;
  color: var(--crim);
}
.conf-text {
  color: var(--muted);
  margin: 4px 0 18px;
  font-size: 0.95rem;
}
.bar-row {
  display: grid;
  grid-template-columns: 115px 1fr 56px;
  gap: 10px;
  align-items: center;
  margin: 10px 0;
  font-size: .92rem;
}
.bar-bg {
  height: 10px;
  background: #f1e4e8;
  border-radius: 99px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  background: var(--crim);
  border-radius: 99px;
}

.how {
  margin-top: 48px;
  background: rgba(255, 255, 255, .75);
  border: 1px solid #f0e3e6;
  border-radius: 24px;
  padding: 28px 20px;
  text-align: center;
}
.how h2 {
  font-family: "Playfair Display", Georgia, serif;
  margin: 0 0 22px;
  color: var(--crim);
  font-size: 1.6rem;
}
.steps {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
}
.step-num {
  width: 50px;
  height: 50px;
  border-radius: 50%;
  background: var(--tint);
  color: var(--crim);
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 auto 10px;
}
.foot {
  text-align: center;
  color: var(--muted);
  font-size: .85rem;
  margin-top: 32px;
}
.foot b {
  color: var(--crim);
}
</style>
""",
    unsafe_allow_html=True,
)

# Header Brand
logo_b64 = get_img_base64("static/img/logo.png")
logo_html = f'<img src="{logo_b64}" alt="">' if logo_b64 else ""
st.markdown(
    f"""
<div class="brand">
  {logo_html}
  <span class="serif">Fashion<b>Vision</b></span>
</div>
""",
    unsafe_allow_html=True,
)

# Layout 2 Kolom
col_left, col_right = st.columns([1.05, 0.95], gap="large")

with col_left:
  categories = [
      ("Kaos", "static/img/kaos.png"),
      ("Kemeja", "static/img/kemeja.png"),
      ("Dress", "static/img/dress.png"),
      ("Celana Pendek", "static/img/celana.png"),
      ("Rok", "static/img/rok.png"),
  ]
  cats_html = ""
  for name, path in categories:
    icon_b64 = get_img_base64(path)
    img_tag = f'<img src="{icon_b64}" alt="{name}">' if icon_b64 else "👕"
    cats_html += f'<div class="cat">{img_tag}<span>{name}</span></div>'

  st.markdown(
      f"""
    <div>
      <span class="badge">✦ AI-POWERED CLASSIFICATION</span>
      <h1 class="hero-title">Discover<br><em>Every Style.</em></h1>
      <p class="lead">Kenali berbagai jenis pakaian dengan teknologi Artificial Intelligence. Cukup unggah foto atau gunakan kamera, dan biarkan AI menganalisis pakaian secara otomatis.</p>
      <p class="eyebrow">EXPLORE CATEGORIES</p>
      <div class="cats">{cats_html}</div>
    </div>
    """,
      unsafe_allow_html=True,
  )

with col_right:
  tab_upload, tab_cam = st.tabs(["📁 Unggah Foto", "📷 Ambil Foto Kamera"])

  with tab_upload:
    uploaded_file = st.file_uploader(
        "Pilih atau seret foto ke sini (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

  with tab_cam:
    camera_file = st.camera_input("Ambil foto pakaian langsung dari kamera")

  active_file = uploaded_file if uploaded_file is not None else camera_file

  if active_file is not None:
    img = Image.open(active_file)
    img = ImageOps.exif_transpose(img)
    st.image(img, caption="Pratinjau Gambar", width="stretch")

    if st.button("✦ Klasifikasikan Pakaian →"):
      with st.spinner("Menganalisis pakaian..."):
        img_resized = img.convert("RGB").resize((224, 224))
        x = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
        proba = model.predict(x, verbose=0)[0]
        urut = np.argsort(proba)[::-1]

        top_label = CLASS_NAMES[urut[0]]
        top_conf = float(proba[urut[0]]) * 100
        note = (
            " (kurang yakin, coba foto yang lebih jelas)" if top_conf < 60 else ""
        )

        bars_html = ""
        for i in urut:
          lbl = CLASS_NAMES[i]
          val = float(proba[i]) * 100
          bars_html += f"""
                    <div class="bar-row">
                      <span>{lbl}</span>
                      <div class="bar-bg"><div class="bar-fill" style="width: {val:.1f}%;"></div></div>
                      <b style="text-align:right;">{val:.1f}%</b>
                    </div>
                    """

        st.markdown(
            f"""
                <div class="hasil-box">
                  <p class="top-label">{top_label}</p>
                  <p class="conf-text">Keyakinan {top_conf:.1f}%{note}</p>
                  {bars_html}
                </div>
                """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
<div class="how">
  <h2>How It Works</h2>
  <div class="steps">
    <div><div class="step-num">01</div><p style="color:#6b5b62;font-size:.9rem;">Unggah Foto</p></div>
    <div><div class="step-num">02</div><p style="color:#6b5b62;font-size:.9rem;">AI Menganalisis</p></div>
    <div><div class="step-num">03</div><p style="color:#6b5b62;font-size:.9rem;">Lihat Hasil</p></div>
  </div>
</div>
<p class="foot">Powered by <b>MobileNetV2</b> · FashionVision Classification</p>
""",
    unsafe_allow_html=True,
)