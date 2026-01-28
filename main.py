"""
Convenience entry point for the face authentication attendance system.

Example:
    python main.py register --name "Alice"
    python main.py attendance --action punch_in
"""

from face_auth_attendance.cli import main


if __name__ == "__main__":
    main()

