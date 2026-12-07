
import tensorflow as tf
from pathlib import Path

# Project configuration
PROJECT_PATH = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_PATH / "dataset"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Load training data and reserve 20% for validation
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "train",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["cats", "dogs"]
)

# Load validation data from the training folder
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "train",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["cats", "dogs"]
)

# Load the separate test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["cats", "dogs"],
    shuffle=False
)

# Normalize pixel values from 0-255 to 0-1
def normalize_images(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels

train_dataset = train_dataset.map(normalize_images)
validation_dataset = validation_dataset.map(normalize_images)
test_dataset = test_dataset.map(normalize_images)

# Improve data loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.prefetch(buffer_size=AUTOTUNE)

# Display dataset information
print("\n========== DATA PREPARATION COMPLETE ==========")

print("Class names:", train_dataset.class_names if hasattr(train_dataset, "class_names") else ["cats", "dogs"])
print("Image dimensions:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Training batches:", tf.data.experimental.cardinality(train_dataset).numpy())
print("Validation batches:", tf.data.experimental.cardinality(validation_dataset).numpy())
print("Testing batches:", tf.data.experimental.cardinality(test_dataset).numpy())

# Inspect one batch
images, labels = next(iter(train_dataset))

print("\nImage batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Minimum pixel value:", tf.reduce_min(images).numpy())
print("Maximum pixel value:", tf.reduce_max(images).numpy())

print("\nData preparation successful!")

