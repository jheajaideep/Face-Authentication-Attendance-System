"""
Attendance (punch-in / punch-out) flow using face recognition.
"""

from typing import List

import cv2
import numpy as np

from .camera import open_default_camera
from .config import FACE_CONFIG
from .detection import detect_largest_face, get_face_detector
from .preprocessing import basic_spoof_check, preprocess_face
from .recognition import load_recognizer
from .storage import load_users, log_attendance


def recognize_and_mark(action: str) -> None:
    """
    Recognize a user's face and record a punch-in or punch-out action.
    """

    if action not in {"punch_in", "punch_out"}:
        raise ValueError("action must be 'punch_in' or 'punch_out'.")

    users = load_users()
    if not users:
        raise RuntimeError("No registered users. Register at least one user before marking attendance.")

    recognizer = load_recognizer()
    detector = get_face_detector()
    capture = open_default_camera()

    print(f"Attendance mode: {action.replace('_', ' ').title()}")
    print("Align your face with the camera. Press 'q' to exit.")

    live_face_history: List[np.ndarray] = []

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                print("Failed to read from camera. Retrying...")
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, face_rect = detect_largest_face(gray, detector)

            if not found:
                live_face_history.clear()  # stale frames must not count as motion
                cv2.putText(frame, "No face detected", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Attendance", frame)
            else:
                processed_face = preprocess_face(gray, face_rect)
                live_face_history.append(processed_face)

                if not basic_spoof_check(live_face_history):
                    text = "Possible spoof detected - move naturally"
                    color = (0, 0, 255)
                    x, y, w, h = face_rect
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.imshow("Attendance", frame)
                else:
                    label, confidence = recognizer.predict(processed_face)
                    x, y, w, h = face_rect
                    if confidence <= FACE_CONFIG.recognition_confidence_threshold and label in users:
                        user_name = users[label]
                        log_attendance(label, user_name, action)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{user_name} ({action.replace('_', ' ')})",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                        cv2.imshow("Attendance", frame)
                        print(f"Marked {action} for {user_name}.")
                        cv2.waitKey(1500)
                        break
                    else:
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.putText(
                            frame,
                            "Unknown face",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )
                        cv2.imshow("Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Attendance marking cancelled by user.")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

