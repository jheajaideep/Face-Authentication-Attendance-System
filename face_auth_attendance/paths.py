"""
Path and directory helpers for the face authentication attendance system.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "face_data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
USERS_FILE = MODEL_DIR / "users.json"
MODEL_FILE = MODEL_DIR / "lbph_face_model.xml"
ATTENDANCE_LOG = LOG_DIR / "attendance_log.csv"


def ensure_directories() -> None:
    """
    Ensure that core directories exist.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def ensure_attendance_log() -> None:
    """
    Ensure that the attendance log file exists with a header row.
    """

    ensure_directories()
    if not ATTENDANCE_LOG.exists():
        ATTENDANCE_LOG.write_text("timestamp,user_id,user_name,action\n", encoding="utf-8")
