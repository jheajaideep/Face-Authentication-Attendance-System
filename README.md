## Face Authentication Attendance System

This project implements a face-based attendance system according to the assignment requirements.

### Project Structure

- `requirements.txt` – Python dependencies.
- `main.py` – Entry point for running the system.
- `face_auth_attendance/` – Application package.
  - `config.py` – Configuration constants (thresholds, image sizes, etc.).
  - `paths.py` – Project paths and directory helpers.
  - `camera.py` – Camera access utilities.
  - `detection.py` – Face detection utilities.
  - `preprocessing.py` – Image preprocessing and basic spoof checking.
  - `storage.py` – User persistence and attendance logging helpers.
  - `recognition.py` – Model training and inference helpers.
  - `registration.py` – User registration flow.
  - `attendance.py` – Punch-in / punch-out flow.
  - `cli.py` – Command-line interface wiring all components together.

Data, model, and log directories (`face_data/`, `models/`, `logs/`) are created automatically at runtime when needed.

See in-code docstrings and comments for details on the model, training process, spoof prevention approach, and known limitations.
