# AGENTS.md — Guidelines & Architecture for AI-Waste-Segregation

## 1. Project Purpose
This project is an AI-Powered Plastic and Waste Detection & Segregation System developed for the **Smart India Hackathon (SIH)** under the **Clean & Green Technology** domain.
The system uses computer vision and real-time YOLO object detection to identify, track, count, and classify waste (specifically targeting plastic/polyethylene), compute an object-based plastic visual composition percentage, recommend appropriate segregation bins, log detection history to an SQLite database, and present actionable analytics on a Streamlit dashboard.

---

## 2. Architecture Overview
The system follows a strict modular and layered architecture:
1. **Input Layer**: Supports Live Webcam, Uploaded Video files (`.mp4`, `.avi`), and Uploaded Image files (`.jpg`, `.png`).
2. **Video & Image Processing**: Powered by OpenCV for frame capture, drawing bounding boxes, and frame formatting.
3. **AI Detection Engine**: Utilizes Ultralytics YOLO (`waste_detector.pt` / `yolov8n.pt`) to output structured detections (bounding box coordinates, class ID, class label, confidence score).
4. **Object Tracking Engine**: Integrates tracking algorithms (e.g., ByteTrack/BoT-SORT) to maintain object IDs across video frames and avoid multi-counting the same physical object.
5. **Analytics & Composition Engine**: Calculates per-class object counts, total counts, and estimated visual plastic composition (`Plastic Count / Total Count * 100`).
6. **Segregation Engine**: Maps waste categories to targeted waste bins (e.g., Plastic Bin, Paper Bin, Metal Bin, Organic Bin).
7. **Database Layer**: Persists detection logs, session records, and summary statistics safely in SQLite (`waste_segregation.db`).
8. **Dashboard UI Layer**: Provides a Streamlit frontend (`dashboard/dashboard.py`) for live streaming, file uploads, historical trend visualization, and alert notifications.

---

## 3. Coding & Engineering Rules
- **Python 3.x**: Write clean, modern, modular Python code adhering to standard conventions.
- **Type Annotations & Docstrings**: Include type hints and docstrings for public classes and functions.
- **No Hardcoded Secrets / Fake Data**: Never invent detection results, metrics (precision, recall, mAP), or dataset statistics.
- **Modular Components**: Keep detection, analytics, database, segregation, and UI modules decoupled.
- **Graceful Error Handling**: Fall back safely when cameras are missing, files are corrupted, or models are uninitialized.

---

## 4. Testing Rules
- Use `pytest` for unit and integration testing.
- Write meaningful unit tests verifying exact data formats, confidence filtering, counting formulas, plastic composition math, database parameterization, and segregation mapping.
- **No Fake Tests**: Do not create trivial tests that only check function existence without evaluating logic.
- Run tests continuously after each incremental implementation phase.

---

## 5. AI / Model Rules
- Use transfer learning starting from light pretrained YOLO models (e.g., `yolov8n.pt`).
- Model inference must be encapsulated in `detection/detector.py` to prevent redundant model reloads.
- Standard custom waste target classes:
  - `0`: plastic
  - `1`: paper
  - `2`: cardboard
  - `3`: metal
  - `4`: glass
  - `5`: organic
- Thresholding: Configurable confidence threshold (default `0.50`). Low-confidence predictions (`< 0.50`) must trigger a user warning for manual verification.

---

## 6. Dataset Rules
- Standard YOLO dataset directory layout:
  `dataset/train/images`, `dataset/train/labels`, `dataset/val/images`, `dataset/val/labels`, `dataset/data.yaml`.
- Run automated dataset validation (`dataset/validate_dataset.py`) before initiating model training to ensure bounding box box bounds, label files, and image file pairing are intact.

---

## 7. Scientific Limitations & Terminology
- **Visual Estimation Only**: RGB computer vision cannot measure physical mass or weight.
- **Approved Metrics**:
  - `Object Count`: Count of discrete detected bounding boxes / tracked IDs.
  - `Estimated Plastic Composition`: `(Plastic Object Count / Total Object Count) * 100` (expressed as visual object percentage).
  - `Plastic Visual Area Ratio`: `(Total Plastic Box Area / Total Frame Area) * 100` (optional spatial metric).
- **Prohibited Claims**: Never label computer-vision visual estimates as "exact weight in kilograms" or "mass percentage".

---

## 8. Command Reference
```bash
# Install dependencies
pip install -r requirements.txt

# Run unit test suite
pytest

# Validate custom dataset
python -m dataset.validate_dataset

# Train custom YOLO model
python -m training.train --epochs 50 --imgsz 640

# Run CLI detector on image/video/webcam
python -m app.main --source webcam
python -m app.main --source videos/sample.mp4
python -m app.main --source images/test.jpg

# Launch Streamlit interactive dashboard
streamlit run dashboard/dashboard.py
```

---

## 9. Instructions for AI Assistance & Future Sessions
- Work strictly in incremental phases.
- Always inspect existing code before making changes.
- Always run tests and verify execution after modifying code.
- Report real outputs, metrics, and logs only.
