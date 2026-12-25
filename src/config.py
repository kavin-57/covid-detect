import os

# Paths are anchored to the project folder, so scripts work from any directory.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODEL_DIR = os.path.join(ROOT_DIR, "models")
REPORT_DIR = os.path.join(ROOT_DIR, "reports")
MODEL_PATH = os.path.join(MODEL_DIR, "covid_classifier.keras")

IMG_SIZE = 299
# Order matters: it is the order of the model's outputs. Names match the data folders.
CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
SEED = 42
