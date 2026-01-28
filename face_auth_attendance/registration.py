"""
User registration flow.
"""

from pathlib import Path

import cv2

from .camera import open_default_camera
from .config import FACE_CONFIG
from .detection import get_face_detector, detect_largest_face
from .paths import DATA_DIR, ensure_directories
from .preprocessing import preprocess_face
from .recognition import train_model
from .storage import load_users, next_user_id, save_users


def register_user(user_name: str) -> None:
    """
    Register a new user by capturing multiple face samples and retraining the model.
    """

    ensure_directories()
    users = load_users()
    user_id = next_user_id(users)
    users[user_id] = user_name
    save_users(users)

    user_dir = DATA_DIR / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)

    detector = get_face_detector()
    capture = open_default_camera()

    print(f"Registering user '{user_name}' with id {user_id}.")
    print(f"Look into the camera. Collecting {FACE_CONFIG.num_samples_per_user} samples...")

    collected = 0
    try:
        while collected < FACE_CONFIG.num_samples_per_user:
            ret, frame = capture.read()
            if not ret:
                print("Failed to read from camera. Retrying...")
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, face_rect = detect_largest_face(gray, detector)

            if not found:
                cv2.putText(
                    frame, "No face detected", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )
                cv2.imshow("Register - Press 'q' to cancel", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Registration cancelled by user.")
                    return
                continue

            processed_face = preprocess_face(gray, face_rect)
            collected += 1
            img_path: Path = user_dir / f"{user_id}_{collected:03d}.png"
            cv2.imwrite(str(img_path), processed_face)

            x, y, w, h = face_rect
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Samples: {collected}/{FACE_CONFIG.num_samples_per_user}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Register - Press 'q' to cancel", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Registration cancelled by user.")
                return
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print("Sample collection completed.")
    train_model()
    print("Model trained with new user data.")

