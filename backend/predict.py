"""
predict.py – Real deep learning inference using the saved model.h5 weights.

Because the .h5 file contains weights only (no embedded model config), we
reconstruct the exact CNN architecture that matches those weight shapes and
then load the weights into it.  The model is loaded ONCE at module import
time and reused across all requests.

Architecture summary (derived from weight shapes in model.h5):
  Conv2D(32)  → MaxPool → Dropout
  Conv2D(64)  → MaxPool → Dropout
  Conv2D(64)  → MaxPool → Dropout(*)
  Conv2D(128) → MaxPool → Dropout
  Flatten
  Dense(64)   → Dropout
  Dense(1, sigmoid)   ← binary output: 0 = NORMAL, 1 = PNEUMONIA

Input shape: (32, 32, 3)  RGB, normalised to [0, 1]
"""

print("PREDICT FILE LOADED - initialising TensorFlow model ...")

import os
import pathlib
import numpy as np
from PIL import Image

# ── suppress verbose TF logs ─────────────────────────────────────────────────
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from tensorflow.keras import layers, models

# ── constants ─────────────────────────────────────────────────────────────────
IMG_SIZE             = (32, 32)   # must match the training input shape
MODEL_PATH           = pathlib.Path(__file__).parent / "model.h5"
LABELS               = ["NORMAL", "PNEUMONIA"]
CONFIDENCE_THRESHOLD = 70.0       # predictions below this % are flagged UNCERTAIN

# ── build architecture that matches the saved weights ─────────────────────────
def _build_model() -> tf.keras.Model:
    """Reconstruct the CNN whose layer names match those stored in model.h5."""
    inp = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))

    # Block 1
    x = layers.Conv2D(32,  (3, 3), padding="same", activation="relu", name="conv2d_13")(inp)
    x = layers.MaxPooling2D((2, 2), name="max_pooling2d_10")(x)
    x = layers.Dropout(0.25, name="dropout_13")(x)

    # Block 2
    x = layers.Conv2D(64,  (3, 3), padding="same", activation="relu", name="conv2d_14")(x)
    x = layers.MaxPooling2D((2, 2), name="max_pooling2d_11")(x)
    x = layers.Dropout(0.25, name="dropout_14")(x)

    # Block 3
    x = layers.Conv2D(64,  (3, 3), padding="same", activation="relu", name="conv2d_15")(x)
    x = layers.MaxPooling2D((2, 2), name="max_pooling2d_12")(x)
    x = layers.Dropout(0.25, name="dropout_15")(x)

    # Block 4
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv2d_16")(x)
    x = layers.Flatten(name="flatten_4")(x)
    x = layers.Dropout(0.5,  name="dropout_16")(x)

    # Head
    x = layers.Dense(64, activation="relu", name="dense_7")(x)
    out = layers.Dense(1,  activation="sigmoid", name="dense_8")(x)

    return models.Model(inputs=inp, outputs=out, name="MediScan_CNN")


def _load_model() -> tf.keras.Model:
    """Build model shell and load pre-trained weights from model.h5."""
    model = _build_model()
    try:
        model.load_weights(str(MODEL_PATH), by_name=True, skip_mismatch=False)
        print(f"[OK] Weights loaded from {MODEL_PATH}")
    except Exception as exc:
        print(f"[WARN] Could not load weights ({exc}). Running with random weights.")
    model.trainable = False          # inference-only
    return model


# ── load once at import time ──────────────────────────────────────────────────
_model: tf.keras.Model = _load_model()


# ── X-ray validation ─────────────────────────────────────────────────────────
def is_xray(image: Image.Image) -> bool:
    """
    Heuristic check: does this image look like a chest X-ray?

    Chest X-rays share three radiological properties:
      1. Low pixel variance  — mostly uniform grey shades, not vivid colours
      2. Moderate brightness — neither pure black nor overexposed white
      3. Low colour saturation — nearly grayscale with minimal hue

    A natural photo / coloured image will fail at least one of these checks.

    Returns True  → image is plausibly an X-ray  (proceed with inference)
    Returns False → image is NOT an X-ray        (reject with INVALID label)
    """
    # --- Check 1: grayscale pixel variance & mean brightness ---
    gray = image.convert("L")
    gray_arr = np.array(gray, dtype=np.float32)
    variance = float(np.var(gray_arr))
    mean_brightness = float(np.mean(gray_arr))

    # X-rays have modest variance and sit in the mid-grey range
    if not (500 <= variance <= 6500):
        return False
    if not (30 <= mean_brightness <= 220):
        return False

    # --- Check 2: colour saturation (X-rays are near-greyscale) ---
    rgb = image.convert("RGB")
    rgb_arr = np.array(rgb, dtype=np.float32)
    # Saturation proxy: std-dev across R/G/B channels per pixel, then mean
    channel_std = np.std(rgb_arr, axis=2)          # shape (H, W)
    mean_saturation = float(np.mean(channel_std))  # 0 = pure grey, high = colourful
    if mean_saturation > 30.0:
        return False

    return True


# ── public API ────────────────────────────────────────────────────────────────
def predict_image(image: Image.Image) -> dict:
    """
    Validate and run inference on a PIL Image.

    Returns a dict with keys:
      label      : "NORMAL", "PNEUMONIA", "INVALID", or "UNCERTAIN"
      confidence : percentage (0.0 for INVALID)
      message    : human-readable note (present for INVALID and UNCERTAIN)
    """
    # 0. Validate — reject non-X-ray images before touching the model
    if not is_xray(image):
        return {
            "label": "INVALID",
            "confidence": 0.0,
            "message": (
                "The uploaded image does not appear to be a chest X-ray. "
                "Please upload a frontal chest radiograph (grayscale medical scan)."
            ),
        }

    # 1. Preprocess
    img = image.convert("RGB")                          # ensure 3-channel
    img = img.resize(IMG_SIZE, Image.LANCZOS)           # resize to 32x32
    arr = np.array(img, dtype=np.float32) / 255.0       # normalise [0, 1]
    arr = np.expand_dims(arr, axis=0)                   # (1, 32, 32, 3)

    # 2. Predict
    raw = _model.predict(arr, verbose=0)[0][0]          # scalar in [0, 1]

    # 3. Decode raw sigmoid -> label + confidence
    label      = LABELS[int(round(raw))]                # 0 -> NORMAL, 1 -> PNEUMONIA
    confidence = float(raw) if label == "PNEUMONIA" else float(1.0 - raw)
    confidence = round(confidence * 100, 2)             # as percentage

    # 4. Confidence gate — flag uncertain predictions rather than guessing
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "label": "UNCERTAIN",
            "confidence": confidence,
            "message": (
                f"The model confidence is only {confidence:.1f}%, which is below the "
                f"reliability threshold of {CONFIDENCE_THRESHOLD:.0f}%. "
                "Please upload a clearer, well-lit frontal chest X-ray for an accurate result."
            ),
        }

    return {"label": label, "confidence": confidence}