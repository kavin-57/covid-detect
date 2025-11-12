import os
import tensorflow as tf
from dataset_loader import get_dataset
from model_builder import create_model
from config import MODEL_PATH, EPOCHS

def train():
    print("[INFO] Loading dataset...")
    train_gen, val_gen = get_dataset()
    print("[INFO] Building model...")
    model = create_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=2,
            verbose=1
        )
    ]
    print("[INFO] Starting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    model.save(MODEL_PATH)
    print(f"[INFO] Model saved to {MODEL_PATH}")
    val_loss, val_acc = model.evaluate(val_gen)
    print(f"[INFO] Final validation accuracy: {val_acc:.4f}")

if __name__ == "__main__":
    train()
