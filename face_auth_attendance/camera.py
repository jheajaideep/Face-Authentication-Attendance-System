"""
Camera access utilities.
"""

import platform

import cv2


def open_default_camera() -> cv2.VideoCapture:
    """
    Open the default camera with the right backend for the OS.

    CAP_DSHOW is Windows-only; on macOS the backend is AVFoundation.
    Using the wrong backend makes the camera fail to open.
    """

    if platform.system() == "Darwin":  # macOS
        capture = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    elif platform.system() == "Windows":
        capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Cannot access camera. Ensure a webcam is available and not in use.")
    return capture
