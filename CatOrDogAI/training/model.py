
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():

    model = models.Sequential([

        # Input image
        layers.Input(shape=(128, 128, 3)),

        # First convolution block
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Second convolution block
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Third convolution block
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Fourth convolution block
        layers.Conv2D(256, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Classification layers
        layers.Flatten(),

        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        # Final binary prediction
        layers.Dense(1, activation="sigmoid")
    ])

    # Configure training
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()

