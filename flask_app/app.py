from email import message

from flask import Flask, request, jsonify, render_template
from pathlib import Path
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import base64

app = Flask(__name__)


app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# limits
MAX_IMAGE_DIMENSION = 4096
MIN_IMAGE_DIMENSION = 32
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
# Locate and load the trained model
PROJECT_PATH = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_PATH / "models" / "cat_dog_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)


def process_image(image_bytes):
    """
    Validate and prepare an uploaded image for the CNN.
    """

    try:
        # Open the image and inspect its actual format
        with Image.open(io.BytesIO(image_bytes)) as img:

            if img.format not in ALLOWED_FORMATS:
                raise ValueError("Unsupported image format.")

            width, height = img.size

            # Check image dimensions
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ValueError("Image dimensions are too small.")

            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError("Image dimensions are too large.")

            # Verify image integrity
            img.verify()

        # Reopen after verification
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            img = img.resize((128, 128))

            image_array = np.array(img, dtype=np.float32) / 255.0

            return np.expand_dims(image_array, axis=0)

    except (Image.UnidentifiedImageError, OSError):
        raise ValueError("The uploaded file is not a valid image.")



@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")



@app.route("/predict", methods=["POST"])
def predict():
    try:
        image_bytes = None

        # Binary file upload
        if "image" in request.files:
            image_file = request.files["image"]

            if not image_file.filename:
                return jsonify({"error": "No file selected."}), 400

            image_bytes = image_file.read()

        # Base64 JSON upload
        elif request.is_json:
            data = request.get_json(silent=True)

            if not isinstance(data, dict):
                return jsonify({"error": "Invalid JSON input."}), 400

            image_data = data.get("image")

            if not isinstance(image_data, str) or not image_data:
                return jsonify({"error": "No valid Base64 image provided."}), 400

            # Remove optional data URL prefix
            if image_data.startswith("data:"):
                if "," not in image_data:
                    return jsonify({"error": "Invalid Base64 data URL."}), 400

                header, image_data = image_data.split(",", 1)

                if ";base64" not in header:
                    return jsonify({"error": "Image must be Base64 encoded."}), 400

            try:
                image_bytes = base64.b64decode(
                    image_data,
                    validate=True
                )
            except Exception:
                return jsonify({"error": "Invalid Base64 encoding."}), 400

        else:
            return jsonify({"error": "Unsupported request format."}), 400

        # Check whether image data exists
        if not image_bytes:
            return jsonify({"error": "Image is empty."}), 400

        # Validate and prepare image
        image_array = process_image(image_bytes)

        # Run prediction
        prediction = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        if not np.isfinite(prediction):
            return jsonify({"error": "Model returned an invalid prediction."}), 500

        if prediction >= 0.5:
            label = "Dog"
            confidence = prediction * 100
        else:
            label = "Cat"
            confidence = (1 - prediction) * 100

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 2)
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception:
        app.logger.exception("Unexpected prediction error")
        return jsonify({"error": "An internal prediction error occurred."}), 500


@app.errorhandler(413)
def request_too_large(error):
    return jsonify({
        "error": "Image upload exceeds the 5 MB limit."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)
