"""
Persistence helpers for users and attendance logs.
"""

import datetime as dt
import json
from typing import Dict

from .paths import ATTENDANCE_LOG, USERS_FILE, ensure_attendance_log, ensure_directories


def load_users() -> Dict[int, str]:
    """
    Load the user-id-to-name mapping.
    """

    if not USERS_FILE.exists():
        return {}
    with USERS_FILE.open("r", encoding="utf-8") as f:
        stored = json.load(f)
    return {int(k): v for k, v in stored.items()}


def save_users(users: Dict[int, str]) -> None:
    """
    Persist the user-id-to-name mapping.
    """

    ensure_directories()
    serializable = {str(k): v for k, v in users.items()}
    with USERS_FILE.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)


def next_user_id(users: Dict[int, str]) -> int:
    """
    Get the next integer user identifier.
    """

    return (max(users.keys()) + 1) if users else 1


def log_attendance(user_id: int, user_name: str, action: str) -> None:
    """
    Append an attendance record to the CSV log.
    """

    ensure_attendance_log()
    timestamp = dt.datetime.now().isoformat(timespec="seconds")
    with ATTENDANCE_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{timestamp},{user_id},{user_name},{action}\n")

