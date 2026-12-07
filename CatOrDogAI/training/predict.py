
import sys
from pathlib import Path

import tensorflow as tf
from PIL import Image
import numpy as np

PROJECT_PATH = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_PATH / "models" / "cat_dog_model.keras"

# Load the trained model
model = tf.keras.models.load_model(MODEL_PATH)

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array, verbose=0)[0][0]

    if prediction >= 0.5:
        label = "Dog"
        confidence = prediction * 100
    else:
        label = "Cat"
        confidence = (1 - prediction) * 100

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python training/predict.py path_to_image")
    else:
        predict_image(sys.argv[1])

