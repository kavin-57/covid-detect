"""Model loading and image preparation shared by the command line and the web app."""
import os

import numpy as np
import tensorflow as tf
from PIL import Image

from config import CLASSES, IMG_SIZE, MODEL_PATH


def load_model():
    # Fall back to the .h5 file written by earlier versions of this project.
    for path in (MODEL_PATH, os.path.splitext(MODEL_PATH)[0] + ".h5"):
        if os.path.exists(path):
            return tf.keras.models.load_model(path, compile=False)
    raise FileNotFoundError(
        f"No trained model at {MODEL_PATH}. Run 'python src/train_model.py' first.")


def prepare(image):
    """PIL image -> batch of one, scaled like the training data."""
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(image, dtype="float32")[None] / 255.0


def predict(model, image):
    scores = model.predict(prepare(image), verbose=0)[0]
    return {name: float(score) for name, score in zip(CLASSES, scores)}
