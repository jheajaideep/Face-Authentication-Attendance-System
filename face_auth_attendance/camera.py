"""
Camera access utilities.
"""

import cv2


def open_default_camera() -> cv2.VideoCapture:
    """
    Open the default camera.

    On Windows, using CAP_DSHOW often avoids driver issues.
    """

    # NOTE: CAP_DSHOW is ignored on non-Windows platforms but is harmless.
    capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not capture.isOpened():
        raise RuntimeError("Cannot access camera. Ensure a webcam is available and not in use.")
    return capture

