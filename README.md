# AI-Based Plastic/Polyethylene Waste Detection and Segregation System

An AI-powered computer vision and deep learning solution developed for the **Smart India Hackathon (SIH)** under the **Clean & Green Technology** domain.

---

## 1. Problem Statement
Improper waste segregation leads to severe environmental pollution, land contamination, and inefficient municipal recycling. Manual waste sorting is slow, hazardous, and error-prone. Municipal sorting facilities require automated, real-time computer vision systems that can identify, classify, and track waste items—specifically targeting single-use plastics and polyethylene—to recommend correct disposal bins.

---

## 2. Solution Overview
This system provides an end-to-end software platform that accepts live webcam streams, uploaded images, or uploaded video files. Using Ultralytics YOLO and object tracking algorithms, the system locates waste objects, classifies them into 6 material streams (`plastic`, `paper`, `cardboard`, `metal`, `glass`, `organic`), tracks objects across video frames to prevent multi-counting, calculates an object-based plastic visual composition percentage, displays color-coded bin recommendations, triggers alert notifications, and logs detection history into an SQLite database for visualization on an interactive Streamlit dashboard.

---

## 3. Key System Features
- **Multi-Source Input Support**: Processes Live Webcam feeds, uploaded images (`.jpg`, `.png`), and uploaded videos (`.mp4`, `.avi`).
- **Real-Time YOLO AI Detection**: Detects waste bounding boxes, class labels, and confidence scores using `WasteDetector`.
- **Object Tracking Engine**: Integrates spatial tracking IDs (`WasteTracker`) to maintain persistent item identities and avoid over-counting across continuous video frames.
- **Estimated Plastic Composition**: Computes `(Plastic Object Count / Total Object Count) * 100` alongside spatial `Plastic Visual Area Ratio`.
- **Segregation Recommendation Engine**: Maps waste categories directly to color-coded target bins (Blue Plastic Bin, Yellow Paper Bin, Grey Metal Bin, Green Organic Bin).
- **Configurable Alert System**: Triggers visual warning notifications when plastic composition percentage exceeds custom thresholds (default `60.0%`).
- **SQLite Database Persistence**: Parameterized relational logging (`waste_segregation.db`) tracking session start/end times, frame numbers, bounding box coordinates, and class counts.
- **Streamlit Hackathon Dashboard**: Interactive web UI featuring live streaming, KPI cards, Plotly analytical charts, and session history tables.
- **Zero Fake Data Policy**: 100% of detections and metrics derive from actual inference and database records.

---

## 4. System Architecture
```
INPUT LAYER (Live Webcam / Video File / Image File)
       │
       ▼
OPENCV PREPROCESSING & FRAME PIPELINE
       │
       ▼
YOLO AI DETECTION ENGINE (Ultralytics - waste_detector.pt / yolov8n.pt)
       │
       ▼
OBJECT TRACKING ENGINE (ByteTrack / Spatial IoU Tracking)
       │
       ▼
ANALYTICS ENGINE (Counts, Object-Based Plastic Visual Composition %)
       │
       ▼
SEGREGATION ENGINE (Rule-Based Bin Mapping)
       │
       ▼
SQLITE DATABASE (waste_segregation.db)
       │
       ▼
STREAMLIT DASHBOARD (Live UI, KPI Cards, Plotly Charts)
```

---

## 5. Technology Stack
- **Language**: Python 3.13 / 3.x
- **Computer Vision**: OpenCV (`cv2`)
- **AI & Deep Learning**: Ultralytics YOLOv8 / PyTorch
- **Data & Analytics**: Pandas, NumPy
- **Dashboard UI**: Streamlit
- **Visualization**: Plotly Express & Plotly Graph Objects
- **Database**: SQLite3 (`waste_segregation.db`)
- **Testing**: pytest (44 unit & integration tests)

---

## 6. Project Directory Structure
```
AI-Waste-Segregation/
│
├── app/
│   ├── __init__.py
│   ├── main.py              # CLI entry point for testing sources
│   ├── config.py            # Central configuration & thresholds
│   └── error_handler.py     # 3-part diagnostic error handler
│
├── detection/
│   ├── __init__.py
│   ├── detector.py          # Core WasteDetector class
│   ├── video_processor.py   # Video stream & camera frame loop
│   └── tracker.py           # WasteTracker spatial IoU tracking
│
├── waste_analytics/
│   ├── __init__.py
│   ├── counter.py           # ObjectCounter per-frame & session logic
│   ├── composition.py       # Plastic percentage & area ratio math
│   └── alerts.py            # Configurable alert threshold engine
│
├── segregation/
│   ├── __init__.py
│   └── recommender.py       # SegregationRecommender bin mapping
│
├── database/
│   ├── __init__.py
│   └── db.py                # SQLite database management & queries
│
├── training/
│   ├── __init__.py
│   ├── train.py             # Custom YOLO model trainer script
│   ├── validate_dataset.py  # Dataset integrity validation script
│   └── evaluate.py          # Model metrics evaluator
│
├── dataset/
│   ├── train/ (images/, labels/)
│   ├── val/   (images/, labels/)
│   ├── data.yaml            # YOLO dataset configuration
│   ├── validate_dataset.py  # Dataset validation entry point
│   └── README.md
│
├── models/
│   ├── README.md
│   └── MODEL_CARD.md        # Model metadata & limitations card
│
├── dashboard/
│   ├── __init__.py
│   └── dashboard.py         # Streamlit web application
│
├── tests/
│   ├── test_setup.py
│   ├── test_detector.py
│   ├── test_counter.py
│   ├── test_composition.py
│   ├── test_segregation.py
│   ├── test_alerts.py
│   ├── test_database.py
│   ├── test_dataset.py
│   ├── test_training.py
│   ├── test_video_processor.py
│   ├── test_tracker.py
│   ├── test_dashboard.py
│   ├── test_error_handler.py
│   └── test_integration.py  # End-to-End integration tests
│
├── videos/
│   └── sample_waste.mp4     # Synthetic test video
├── output/
│   └── sample_test.jpg      # Synthetic test image
├── requirements.txt
├── README.md
├── AGENTS.md                # Project guidelines & AI rules
├── DEMO_SCRIPT.md           # 3-to-5 minute judge demo script
├── HACKATHON_NOTES.md       # SIH judge Q&A guide
└── .gitignore
```

---

## 7. Installation & Setup

### Step 1: Clone or Open Project Directory
```bash
cd AI-Waste-Segregation
```

### Step 2: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run Unit & Integration Test Suite
```bash
python -m pytest
```

---

## 8. Dataset Preparation, Validation & Training

### Dataset Directory Layout
```
dataset/
├── train/ (images/, labels/)
├── val/   (images/, labels/)
└── data.yaml
```

### Initial Waste Classes
- `0`: plastic
- `1`: paper
- `2`: cardboard
- `3`: metal
- `4`: glass
- `5`: organic

### Validate Custom Dataset
Run automated dataset verification before training:
```bash
python -m dataset.validate_dataset
```

### Train Custom YOLO Model
```bash
python -m training.train --epochs 50 --imgsz 640
```
Best trained weights automatically save to `models/waste_detector.pt`.

---

## 9. Running CLI Waste Detection

### Image Detection
```bash
python -m app.main --source output/sample_test.jpg
```

### Video File Detection
```bash
python -m app.main --source videos/sample_waste.mp4
```

### Live Webcam Detection
```bash
python -m app.main --source webcam
```

---

## 10. Launching Streamlit Web Dashboard
```bash
streamlit run dashboard/dashboard.py
```
Open `http://localhost:8501` in your web browser.

---

## 11. Scientific Limitations
- **Visual Estimation Only**: RGB computer vision measures visual object counts and bounding box spatial ratios. It cannot measure physical mass or weight in kilograms.
- **Approved Metrics**:
  - `Object Count`: Count of discrete detected bounding boxes / tracked IDs.
  - `Estimated Plastic Composition`: `(Plastic Object Count / Total Object Count) * 100` (expressed as visual object percentage).
  - `Plastic Visual Area Ratio`: `(Total Plastic Box Area / Total Frame Area) * 100` (spatial metric).

---

## 12. Hackathon Demo Instructions
Refer to [DEMO_SCRIPT.md](file:///c:/Users/nishv/Documents/AI-Waste-Segregation/DEMO_SCRIPT.md) for the 3-to-5 minute judge presentation workflow and [HACKATHON_NOTES.md](file:///c:/Users/nishv/Documents/AI-Waste-Segregation/HACKATHON_NOTES.md) for technical Q&A answers.
