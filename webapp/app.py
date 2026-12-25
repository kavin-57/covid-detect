import os
import sys

import streamlit as st
from PIL import Image, UnidentifiedImageError

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inference import load_model, predict  # noqa: E402

st.title("COVID-19 Chest X-ray Classification")
st.write("Upload a chest X-ray to see how the model classifies it.")
st.warning("Student project for learning. Not a medical device: never use it for diagnosis.")


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

uploaded = st.file_uploader("Upload chest X-ray", type=["jpg", "jpeg", "png"])

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("That file could not be read as an image.")
        st.stop()
    scores = predict(model, image)
    label = max(scores, key=scores.get)
    st.image(image, caption=f"Prediction: {label} ({scores[label]:.1%})")
    for name, score in scores.items():
        st.progress(score, text=f"{name}: {score:.1%}")
