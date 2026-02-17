import numpy as np
import tensorflow as tf
import os

# Load model only once
MODEL_PATH = os.path.join("model", "model.h5")
model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = 128  # Must match training size


def preprocess_image(img_path):
    # Load image
    img = tf.keras.utils.load_img(
        img_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    # Convert to numpy array
    img_array = tf.keras.utils.img_to_array(img)

    # Normalize (important)
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def cnn_predict(img_path):
    img_array = preprocess_image(img_path)

    # Model prediction (binary classification assumed)
    prediction = model.predict(img_array, verbose=0)

    # Extract scalar value safely
    prediction_value = float(prediction[0][0])

    # If model output >= 0.5 → Real
    if prediction_value >= 0.5:
        label = "Real Image"
        confidence = prediction_value * 100
    else:
        label = "AI Generated Image"
        confidence = (1 - prediction_value) * 100

    # ✅ IMPORTANT: return ONLY 2 values
    return label, round(confidence, 2)
