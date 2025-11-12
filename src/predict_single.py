import tensorflow as tf
import numpy as np
import cv2
import sys
from config import MODEL_PATH, IMG_HEIGHT, IMG_WIDTH, CLASSES

def predict_single(image_path):
    print("[INFO] Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"[INFO] Reading image from: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)
    class_index = np.argmax(preds, axis=1)[0]
    confidence = preds[0][class_index]
    predicted_class = CLASSES[class_index]
    print(f"\nPrediction: {predicted_class} (Confidence: {confidence:.2f})")
    return predicted_class, confidence

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict_single.py <path_to_image>")
        sys.exit(1)
    image_path = sys.argv[1]
    predict_single(image_path)
