import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# ── Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="✏️",
    layout="centered"
)

# ── Load model (cached) ──────────────────────────────────
@st.cache_resource
def load_digit_model():
    return load_model("model/digit_model.h5")

model = load_digit_model()

# ── Helpers ──────────────────────────────────────────────
def preprocess_canvas(img_array):
    """RGBA canvas (280×280) → normalized CNN input (1, 28, 28, 1)"""
    img = Image.fromarray(img_array.astype("uint8"), "RGBA")
    img = img.convert("L")
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1)


def preprocess_upload(pil_image):
    """
    Uploaded image → (1, 28, 28, 1).
    Auto-inverts: if background is light (natural scan), invert to match MNIST format.
    """
    img  = pil_image.convert("L")
    arr  = np.array(img)
    if np.mean(arr) > 127:          # light bg → dark digit → invert
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1)


def run_prediction(img_tensor):
    probs      = model.predict(img_tensor, verbose=0)[0]
    digit      = int(np.argmax(probs))
    confidence = float(probs[digit]) * 100
    return digit, confidence, probs


# ── UI ───────────────────────────────────────────────────
st.title("✏️ Handwritten Digit Recognizer")
st.markdown(
    "Draw a digit **0–9** or upload an image. "
    "A CNN trained on 60,000 MNIST samples will classify it."
)
st.divider()

tab_draw, tab_upload = st.tabs(["🎨 Draw", "📁 Upload"])

# ─ Tab 1: Draw ───────────────────────────────────────────
with tab_draw:
    st.markdown("**Draw inside the black box below:**")

    canvas = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

    _, col_btn, _ = st.columns([1, 1, 1])
    with col_btn:
        predict_btn = st.button("🔍 Predict", use_container_width=True)

    if predict_btn:
        if canvas.image_data is not None:
            if canvas.image_data[:, :, :3].sum() < 100:
                st.warning("Canvas looks empty — draw a digit first!")
            else:
                digit, confidence, probs = run_prediction(
                    preprocess_canvas(canvas.image_data)
                )
                st.divider()
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Predicted Digit", f"  {digit}  ")
                    st.metric("Confidence", f"{confidence:.2f}%")
                with col_b:
                    st.markdown("**All class probabilities:**")
                    st.bar_chart({str(i): float(probs[i]) for i in range(10)})
        else:
            st.warning("Draw something first!")

# ─ Tab 2: Upload ─────────────────────────────────────────
with tab_upload:
    st.markdown("**Upload a handwritten digit image (PNG/JPG):**")
    uploaded = st.file_uploader(
        "Choose an image", type=["png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )

    if uploaded:
        pil_img = Image.open(uploaded)
        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_img, caption="Uploaded Image", width=200)
        with col2:
            digit, confidence, probs = run_prediction(
                preprocess_upload(pil_img)
            )
            st.metric("Predicted Digit", f"  {digit}  ")
            st.metric("Confidence", f"{confidence:.2f}%")

        st.markdown("**All class probabilities:**")
        st.bar_chart({str(i): float(probs[i]) for i in range(10)})

st.divider()
st.caption("TensorFlow/Keras CNN · Trained on MNIST (60K samples) · ~99% test accuracy")