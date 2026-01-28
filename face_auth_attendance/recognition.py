"""
Model training and face recognition helpers.
"""

from typing import List, Tuple

import cv2
import numpy as np

from .config import FACE_CONFIG, LBPH_CONFIG
from .paths import DATA_DIR, MODEL_FILE, ensure_directories


def create_recognizer() -> "cv2.face_LBPHFaceRecognizer":
    """
    Create an LBPH face recognizer.

    NOTE: This requires OpenCV's face module, which is provided by `opencv-contrib-python`.
    """

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "cv2.face module not found. Install 'opencv-contrib-python' instead of 'opencv-python'."
        )
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=LBPH_CONFIG.radius,
        neighbors=LBPH_CONFIG.neighbors,
        grid_x=LBPH_CONFIG.grid_x,
        grid_y=LBPH_CONFIG.grid_y,
    )
    return recognizer


def load_training_data() -> Tuple[List[np.ndarray], List[int]]:
    """
    Load all stored face images and their labels.
    """

    images: List[np.ndarray] = []
    labels: List[int] = []

    for user_dir in DATA_DIR.glob("user_*"):
        try:
            user_id = int(user_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue

        for img_file in user_dir.glob("*.png"):
            img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (FACE_CONFIG.face_height, FACE_CONFIG.face_width):
                # TODO: Add a small migration/cleanup script for mismatched image sizes if needed.
                continue
            images.append(img)
            labels.append(user_id)

    if not images:
        raise RuntimeError("No training images found. Register at least one user before training.")
    return images, labels


def train_model() -> None:
    """
    Train the LBPH model using all stored face images.
    """

    ensure_directories()
    images, labels = load_training_data()
    recognizer = create_recognizer()
    recognizer.train(images, np.array(labels, dtype=np.int32))
    recognizer.save(str(MODEL_FILE))


def load_recognizer() -> "cv2.face_LBPHFaceRecognizer":
    """
    Load a trained LBPH model from disk.
    """

    if not MODEL_FILE.exists():
        raise RuntimeError("Trained model not found. Register at least one user before marking attendance.")
    recognizer = create_recognizer()
    recognizer.read(str(MODEL_FILE))
    return recognizer

