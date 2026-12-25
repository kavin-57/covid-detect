import os

import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (BATCH_SIZE, CLASSES, DATA_DIR, IMG_SIZE, SEED,
                    TEST_SPLIT, VALIDATION_SPLIT)

EXTENSIONS = (".png", ".jpg", ".jpeg")


def list_images():
    """One row per X-ray. Uses <class>/images/ if present, so masks are never loaded."""
    rows = []
    for label in CLASSES:
        folder = os.path.join(DATA_DIR, label)
        if os.path.isdir(os.path.join(folder, "images")):
            folder = os.path.join(folder, "images")
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing class folder: {folder} (see README, 'Get the data')")
        rows += [(os.path.join(folder, name), label)
                 for name in sorted(os.listdir(folder))
                 if name.lower().endswith(EXTENSIONS)]
    return pd.DataFrame(rows, columns=["path", "label"])


def split_images(frame):
    """Stratified train / validation / test split, the same on every run."""
    rest, test = train_test_split(
        frame, test_size=TEST_SPLIT, stratify=frame["label"], random_state=SEED)
    train, val = train_test_split(
        rest, test_size=VALIDATION_SPLIT / (1 - TEST_SPLIT),
        stratify=rest["label"], random_state=SEED)
    return train, val, test


def get_dataset():
    train, val, test = split_images(list_images())

    # Only training images are augmented. No horizontal flip: it would move the heart.
    augmented = ImageDataGenerator(
        rescale=1. / 255, rotation_range=10, zoom_range=0.1,
        width_shift_range=0.1, height_shift_range=0.1, shear_range=0.1)
    plain = ImageDataGenerator(rescale=1. / 255)

    def flow(generator, frame, shuffle):
        return generator.flow_from_dataframe(
            frame, x_col="path", y_col="label", classes=CLASSES,
            target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
            class_mode="categorical", interpolation="bilinear",
            shuffle=shuffle, seed=SEED)

    return flow(augmented, train, True), flow(plain, val, False), flow(plain, test, False)


if __name__ == "__main__":
    for name, generator in zip(("Train", "Validation", "Test"), get_dataset()):
        print(f"{name} samples: {generator.samples}")
