import os
DATA_DIR = os.path.join("data")
IMG_HEIGHT = 299
IMG_WIDTH = 299
MASK_HEIGHT = 256
MASK_WIDTH = 256
IMG_SIZE = 299
CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
MODEL_DIR = os.path.join("models")
MODEL_PATH = os.path.join(MODEL_DIR, "covid_classifier.h5")
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.2
SEED = 42
os.makedirs(MODEL_DIR, exist_ok=True)
