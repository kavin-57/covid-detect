import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from dataset_loader import get_dataset
from config import MODEL_PATH, CLASSES

def evaluate_model():
    print("[INFO] Loading validation dataset...")
    _, val_gen = get_dataset()
    print("[INFO] Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Evaluating model...")
    val_loss, val_acc = model.evaluate(val_gen)
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print("[INFO] Generating predictions...")
    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    print("\n[INFO] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_model()
