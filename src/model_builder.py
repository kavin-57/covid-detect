import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, Rescaling
from tensorflow.keras.optimizers import Adam
from config import IMG_SIZE, CLASSES

def create_model():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # Callers pass pixels in [0, 1]; InceptionV3's ImageNet weights expect [-1, 1].
    scaled = Rescaling(2.0, offset=-1.0)(inputs)
    base_model = InceptionV3(
        weights='imagenet',
        include_top=False,
        input_tensor=scaled
    )
    for layer in base_model.layers:
        layer.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(len(CLASSES), activation='softmax')(x)
    model = Model(inputs=inputs, outputs=predictions)
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

if __name__ == "__main__":
    model = create_model()
    model.summary()
