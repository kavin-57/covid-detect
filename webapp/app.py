import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.config import IMG_SIZE, CLASSES, MODEL_PATH

st.title("COVID-19 Lung X-ray Classification")
st.write("Upload a chest X-ray image to predict the diagnosis.")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

uploaded_img = st.file_uploader("Upload Chest X-ray", type=["jpg", "jpeg", "png"])

if uploaded_img:
    img = Image.open(uploaded_img).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_arr = np.array(img) / 255.0
    pred = model.predict(tf.expand_dims(img_arr, axis=0))[0]
    for i, cls in enumerate(CLASSES):
        st.write(f"{cls}: {pred[i]*100:.2f}%")
    label = CLASSES[np.argmax(pred)]
    prob = np.max(pred)
    st.image(img, caption=f"Prediction: {label} ({prob*100:.2f}%)", use_column_width=True)
