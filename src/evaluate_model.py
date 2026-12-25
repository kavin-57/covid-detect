import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)

from config import CLASSES, REPORT_DIR
from dataset_loader import get_dataset
from inference import load_model


def evaluate_model():
    print("[INFO] Loading test set (images the training never saw)...")
    _, _, test_gen = get_dataset()
    model = load_model()
    predicted = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    actual = test_gen.classes
    labels = list(range(len(CLASSES)))
    report = classification_report(
        actual, predicted, labels=labels, target_names=CLASSES, zero_division=0)
    print(report)

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
    ConfusionMatrixDisplay(
        confusion_matrix(actual, predicted, labels=labels), display_labels=CLASSES
    ).plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Confusion Matrix (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"), dpi=150)
    print(f"[INFO] Saved to {REPORT_DIR}")


if __name__ == "__main__":
    evaluate_model()
