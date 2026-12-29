"""
Configuration constants for the face authentication attendance system.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FaceConfig:
    num_samples_per_user: int = 30
    face_width: int = 200
    face_height: int = 200
    recognition_confidence_threshold: float = 70.0  # lower = stricter


@dataclass(frozen=True)
class SpoofConfig:
    motion_window: int = 10  # frames
    motion_threshold: float = 2.0  # average pixel difference (0-255 scale); calibrate with printed motion_score


@dataclass(frozen=True)
class LBPHConfig:
    radius: int = 1
    neighbors: int = 8
    grid_x: int = 8
    grid_y: int = 8


FACE_CONFIG = FaceConfig()
SPOOF_CONFIG = SpoofConfig()
LBPH_CONFIG = LBPHConfig()
