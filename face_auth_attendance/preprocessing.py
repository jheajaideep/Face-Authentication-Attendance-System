"""
Image preprocessing and basic spoof detection.
"""

from typing import List, Tuple

import cv2
import numpy as np

from .config import FACE_CONFIG, SPOOF_CONFIG


def preprocess_face(gray_frame: np.ndarray, face_rect: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Crop, normalize, and resize the face region.
    """

    x, y, w, h = face_rect
    face_roi = gray_frame[y : y + h, x : x + w]
    equalized = cv2.equalizeHist(face_roi)
    resized = cv2.resize(equalized, (FACE_CONFIG.face_width, FACE_CONFIG.face_height))
    return resized


def _measure_face_motion(face_frames: List[np.ndarray]) -> float:
    if len(face_frames) < 2:
        return 0.0
    diffs = []
    for prev, curr in zip(face_frames[:-1], face_frames[1:]):
        diff = cv2.absdiff(prev, curr)
        diffs.append(float(np.mean(diff)))
    return float(np.mean(diffs)) if diffs else 0.0


def basic_spoof_check(face_history: List[np.ndarray]) -> bool:
    """
    Return True if the face appears "live" based on motion, False if possibly spoofed.
    """

    if len(face_history) < SPOOF_CONFIG.motion_window:
        return False  # insufficient evidence: wait for more frames, do not mark yet
    motion_score = _measure_face_motion(face_history[-SPOOF_CONFIG.motion_window :])
    # Debug aid for calibration: compare a real face vs a still photo,
    # then set motion_threshold between the two scores in config.py.
    print(f"motion_score={motion_score:.2f} threshold={SPOOF_CONFIG.motion_threshold}")
    return motion_score >= SPOOF_CONFIG.motion_threshold

