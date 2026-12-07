
from pathlib import Path

from model import build_model
from prepare_data import test_dataset
import tensorflow as tf

PROJECT_PATH = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_PATH / "models" / "cat_dog_model.keras"

# Load the saved model
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate using the test dataset
test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTest Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

