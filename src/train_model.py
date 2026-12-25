import os

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import EPOCHS, MODEL_DIR, MODEL_PATH
from dataset_loader import get_dataset
from model_builder import create_model


def train():
    print("[INFO] Loading dataset...")
    train_gen, val_gen, _ = get_dataset()

    # The classes are very uneven, so rarer ones count for more.
    labels = np.array(train_gen.classes)
    present = np.unique(labels)
    weights = compute_class_weight("balanced", classes=present, y=labels)
    class_weight = {int(c): float(w) for c, w in zip(present, weights)}

    print("[INFO] Building model...")
    model = create_model()
    os.makedirs(MODEL_DIR, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, verbose=1),
    ]
    print("[INFO] Starting training...")
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS,
              class_weight=class_weight, callbacks=callbacks)
    print(f"[INFO] Best model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
