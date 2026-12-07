
import tensorflow as tf
from pathlib import Path

from model import build_model
from prepare_data import (
    train_dataset,
    validation_dataset
)

# Project paths
PROJECT_PATH = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_PATH / "models" / "cat_dog_model.keras"

# Build our CNN
model = build_model()

# Training configuration
EPOCHS = 10

# Save the best model during training
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

# Stop training if validation stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stopping]
)

print("\nTraining complete!")

print("Final training accuracy:",
      history.history["accuracy"][-1])

print("Final validation accuracy:",
      history.history["val_accuracy"][-1])

print("Best model saved to:", MODEL_PATH)

