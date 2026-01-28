"""
Face detection helpers.
"""

import os
from typing import Tuple

import cv2


def get_face_detector() -> cv2.CascadeClassifier:
    """
    Create a frontal-face Haar cascade detector.
    """

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        raise RuntimeError("Haar cascade file not found. Ensure OpenCV is installed correctly.")
    return cv2.CascadeClassifier(cascade_path)


def detect_largest_face(gray_frame, detector: cv2.CascadeClassifier) -> Tuple[bool, Tuple[int, int, int, int]]:
    """
    Detect faces and return the largest one (if any).
    """

    faces = detector.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return False, (0, 0, 0, 0)
    largest = max(faces, key=lambda rect: rect[2] * rect[3])
    return True, tuple(largest)

