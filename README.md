# ♻️ AI Waste Intel — Plastic & Waste Segregation System

> **See waste. Understand waste. Sort waste.**
>
> An AI-powered computer-vision system for the **Smart India Hackathon (SIH)** under the **Clean & Green Technology** domain. It detects waste in images, videos, and live camera input; separates **plastic** from **other objects**; estimates plastic composition visually; recommends a segregation bin; and logs every session for dashboard analytics.

`Python 3.10+` · `Ultralytics YOLOv8` · `OpenCV` · `Streamlit` · `Plotly` · `SQLite`

---

## 📖 Contents

- [✨ At a Glance](#-at-a-glance)
- [🎯 Problem & Solution](#-problem--solution)
- [🔄 How It Works](#-how-it-works)
- [🧩 Key Features](#-key-features)
- [🗂️ Project Structure](#️-project-structure)
- [🚀 Quick Start](#-quick-start)
- [🖥️ Running the System](#️-running-the-system)
- [⚙️ Configuration](#️-configuration)
- [📊 Metrics & Formulas](#-metrics--formulas)
- [🗄️ Database](#️-database)
- [🧪 Dataset & Training](#-dataset--training)
- [✅ Testing](#-testing)
- [⚠️ Limitations & Project Notes](#️-limitations--project-notes)
- [📚 Documentation](#-documentation)

---

## ✨ At a Glance

| Item | Details |
|---|---|
| **Purpose** | Detect and segregate plastic/polythene waste from other objects to support cleaner recycling workflows. |
| **Inputs** | Live webcam, uploaded images, uploaded videos, and Streamlit camera snapshots. |
| **AI model** | `models/waste_detector.pt` when available; otherwise falls back to `yolov8n.pt`. |
| **Runtime classes** | `plastic` vs `other_object` — see [`app/config.py`](app/config.py). |
| **Plastic subtypes shown** | Polythene / Poly Cover · Plastic Bottle · Plastic Container · Plastic Item. |
| **Main outputs** | Annotated media, bounding boxes, confidence scores, tracking IDs, counts, visual plastic %, bin recommendation, alert state. |
| **Dashboard** | Streamlit app at `dashboard/dashboard.py` — Overview, AI Detection, Smart Segregation, Analytics, Detection History, System/Model. |
| **Storage** | SQLite database: `database/waste_segregation.db` (created/initialized by the app). |
| **Tests** | 51 test functions across 15 test files under [`tests/`](tests/). |

> [!IMPORTANT]
> This project reports **visual estimates only**. RGB computer vision can count objects and measure bounding-box coverage, but it cannot measure physical weight or mass.

---

## 🎯 Problem & Solution

### The problem

Poor waste segregation contaminates recyclable streams, increases landfill burden, and makes manual sorting slow, hazardous, and error-prone — especially for plastic and polythene, which are lightweight, widespread, and frequently mixed with other waste.

### The solution

AI Waste Intel combines object detection, tracking, analytics, and bin guidance into one modular pipeline:

1. **Detect** waste objects with YOLO.
2. **Classify** each detection primarily as **plastic** or **other_object**.
3. **Track** objects across video frames so the same item is not repeatedly counted as a new item.
4. **Measure** object counts and estimated visual plastic composition.
5. **Recommend** the appropriate bin and flag high-plastic frames.
6. **Persist** sessions and detections in SQLite for history and trends.

---

## 🔄 How It Works

```mermaid
flowchart LR
  A["📷 Webcam / 🖼️ Image / 🎬 Video"] --> B["OpenCV frame capture"]
  B --> C["WasteDetector<br/>YOLO inference"]
  C --> D["Label mapping<br/>plastic vs other_object"]
  D --> E["IoU WasteTracker<br/>persistent track IDs"]
  E --> F["ObjectCounter + Composition<br/>counts & visual plastic %"]
  F --> G["SegregationRecommender<br/>bin guidance"]
  F --> H["Alert check<br/>plastic >= 60%"]
  G --> I[("SQLite<br/>waste_segregation.db")]
  H --> I
  I --> J["Streamlit Dashboard<br/>KPIs, charts & history"]
```

### Pipeline responsibilities

| Stage | Module | Responsibility |
|---|---|---|
| Configuration | [`app/config.py`](app/config.py) | Model paths, thresholds, class map, COCO-to-waste mapping, DB path. |
| CLI entry point | [`app/main.py`](app/main.py) | Runs detection on webcam, image, or video sources. |
| Detection | [`detection/detector.py`](detection/detector.py) | Loads YOLO once, runs full-frame + quadrant-tile inference, filters duplicates with NMS-style fusion, annotates frames. |
| Tracking | [`detection/tracker.py`](detection/tracker.py) | Custom IoU tracker that assigns persistent IDs across frames. |
| Video processing | [`detection/video_processor.py`](detection/video_processor.py) | Frame loop, FPS overlay, optional GUI window, optional annotated-video export. |
| Counting | [`waste_analytics/counter.py`](waste_analytics/counter.py) | Per-frame counts and session counts based on unique tracking IDs. |
| Composition | [`waste_analytics/composition.py`](waste_analytics/composition.py) | Visual plastic composition % and plastic bounding-box area ratio. |
| Alerts | [`waste_analytics/alerts.py`](waste_analytics/alerts.py) | Flags high plastic composition at/above the configured threshold. |
| Segregation | [`segregation/recommender.py`](segregation/recommender.py) | Maps classes to bin names, colors, icons, and instructions. |
| Database | [`database/db.py`](database/db.py) | SQLite sessions/detections, parameterized queries, device-scoped history. |
| Dashboard | [`dashboard/dashboard.py`](dashboard/dashboard.py) | Streamlit UI for detection, segregation guidance, analytics, and history. |
| Error handling | [`app/error_handler.py`](app/error_handler.py) | User-friendly **What / Why / How to fix** diagnostics. |

---

## 🧩 Key Features

| Feature | What it does | Where to look |
|---|---|---|
| 🎥 Multi-source input | CLI accepts webcam feeds, images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), and videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`). | [`app/main.py`](app/main.py), [`detection/video_processor.py`](detection/video_processor.py) |
| 🧠 YOLO detection | Loads `models/waste_detector.pt` if present, else falls back to `yolov8n.pt`; returns structured detections with box, class, subtype, confidence, size, and center. | [`detection/detector.py`](detection/detector.py) |
| 🔍 Dense tiling scan | Runs a full-frame pass plus overlapping quadrant tiles on frames of at least 300×300, helping smaller/dense items be detected, then fuses results. | `WasteDetector.detect()` |
| ♻️ Plastic-focused mapping | Maps COCO/custom labels to either `plastic` or `other_object`; plastic items also receive a subtype such as “Polythene / Poly Cover” or “Plastic Bottle.” | [`app/config.py`](app/config.py), [`detection/detector.py`](detection/detector.py) |
| 🆔 IoU object tracking | Matches detections to existing tracks by class + IoU (`>= 0.30`); tracks expire after more than 15 missed frames. | [`detection/tracker.py`](detection/tracker.py) |
| 🔢 Session counting | Counts each unique `track_id` once per session to avoid recounting the same physical item across frames. | [`waste_analytics/counter.py`](waste_analytics/counter.py) |
| 📊 Visual composition | Computes estimated plastic composition from object counts and an optional plastic visual area ratio from bounding boxes. | [`waste_analytics/composition.py`](waste_analytics/composition.py) |
| 🚨 Plastic alerts | Triggers a high-plastic warning when composition is at least the threshold (default **60.0%**) and greater than zero. | [`waste_analytics/alerts.py`](waste_analytics/alerts.py) |
| 🗑️ Bin guidance | `plastic` → **Blue Plastic Bin**; `other_object`/`unknown` → **Green General Waste Bin**. | [`segregation/recommender.py`](segregation/recommender.py) |
| 🗄️ SQLite logging | Stores sessions and per-detection rows with timestamps, frame number, class, confidence, track ID, box coordinates, and `device_id`. | [`database/db.py`](database/db.py) |
| 📈 Streamlit dashboard | Overview KPIs from DB history, image/camera detection, segregation view, Plotly analytics, detection-history table, and model/system page. | [`dashboard/dashboard.py`](dashboard/dashboard.py) |
| 🧱 Dataset tooling | Validates YOLO datasets, scrapes Wikimedia images, generates synthetic samples, auto-annotates, splits train/val, and trains a custom YOLO model. | [`dataset/`](dataset/), [`training/train.py`](training/train.py) |

---

## 🗂️ Project Structure

```text
AI-Waste-Segregation/
├── app/
│   ├── main.py                 # CLI: webcam / image / video detection
│   ├── config.py               # Paths, thresholds, class & label mappings
│   └── error_handler.py        # What / Why / How-to-fix error messages
│
├── dashboard/
│   └── dashboard.py            # Streamlit dashboard (AI Waste Intel UI)
│
├── database/
│   └── db.py                   # SQLite sessions, detections, history queries
│
├── dataset/
│   ├── train/images|labels/    # YOLO training split
│   ├── val/images|labels/      # YOLO validation split
│   ├── raw/                    # Scraped/synthetic staging area
│   ├── data.yaml               # YOLO dataset config (see alignment note below)
│   ├── scraper.py              # Wikimedia scrape + synthetic data + auto-annotation
│   └── validate_dataset.py     # Dataset integrity validator
│
├── detection/
│   ├── detector.py             # WasteDetector: YOLO inference + annotation
│   ├── tracker.py              # WasteTracker: IoU-based persistent IDs
│   └── video_processor.py      # Webcam/video frame pipeline + export
│
├── models/
│   ├── waste_detector.pt       # Custom trained weights (if trained locally)
│   ├── MODEL_CARD.md           # Model notes & limitations
│   └── README.md
│
├── segregation/
│   └── recommender.py          # Class → bin recommendation engine
│
├── tests/                      # Pytest unit & integration tests
│
├── training/
│   ├── train.py                # Custom YOLO training pipeline
│   └── validate_dataset.py     # Thin wrapper over dataset validator
│
├── videos/
│   └── sample_waste.mp4        # Sample video for CLI/video-pipeline checks
│
├── waste_analytics/
│   ├── counter.py              # Frame + session object counting
│   ├── composition.py          # Plastic composition & area-ratio math
│   └── alerts.py               # High-plastic alert logic
│
├── DEMO_SCRIPT.md              # 3–5 minute hackathon demo flow
├── HACKATHON_NOTES.md          # Judge Q&A and technical notes
├── AGENTS.md                   # Project rules for contributors/AI sessions
└── requirements.txt
```

> Generated files such as `runs/`, `*.pt` weights, `*.db` databases, and most `output/` artifacts are ignored by Git (see [`.gitignore`](.gitignore)).

---

## 🚀 Quick Start

### Prerequisites

- Python **3.10+** (the dashboard uses modern type syntax such as `X | None`)
- A webcam **only if** you want live-camera mode
- Internet access for `pip install` and optional dataset scraping

### 1) Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Verify the project

```bash
python -m pytest -q
```

---

## 🖥️ Running the System

### Option A — Command-line detection

#### Detect on an image

```bash
python -m app.main --source path/to/image.jpg
```

Annotated output is saved under `output/` by default.

#### Detect on a video file

```bash
python -m app.main --source videos/sample_waste.mp4
```

#### Live webcam

```bash
python -m app.main --source webcam
```

Press **`Q`** in the OpenCV window to stop a live stream.

#### Useful CLI options

| Option | Meaning |
|---|---|
| `--source` | `webcam`, `0`, an image path, or a video path. Default: `webcam`. |
| `--conf` | Confidence threshold from `0.0` to `1.0`. Default comes from `CONFIDENCE_THRESHOLD` in [`app/config.py`](app/config.py). |
| `--output` | Optional path for annotated image/video output. |
| `--show` | Show the OpenCV preview window for file/video sources. Webcam shows the window by default. |

Example with explicit settings:

```bash
python -m app.main --source videos/sample_waste.mp4 --conf 0.25 --output output/annotated_sample.mp4
```

### Option B — Streamlit dashboard

```bash
streamlit run dashboard/dashboard.py
```

Then open the local URL shown in the terminal (typically `http://localhost:8501`).

#### Dashboard flow

1. **Overview** — database-backed totals for detections and plastic items.
2. **AI Detection** — upload an image or take a browser camera snapshot; view annotated results, counts, breakdown, and normal/high-plastic status.
3. **Smart Segregation** — view bin cards and the latest segregation feed state.
4. **Analytics** — plastic-composition trend by session and plastic/other material split.
5. **Detection History** — recent session table for the current device ID.
6. **System/Model** — model/database information and a reload button for cached weights.

> [!TIP]
> The dashboard groups history by a persistent browser `device_id` cookie (with a session fallback). Use **Reset Device Logs** in the sidebar to clear only that device’s records.

---

## ⚙️ Configuration

Central settings live in [`app/config.py`](app/config.py):

| Setting | Current value | Meaning |
|---|---:|---|
| `DEFAULT_MODEL_PATH` | `models/waste_detector.pt` | Preferred custom YOLO weights. |
| `FALLBACK_MODEL_NAME` | `yolov8n.pt` | Lightweight pretrained fallback if custom weights are missing. |
| `CONFIDENCE_THRESHOLD` | `0.25` | Default CLI/dashboard detection confidence (25%). |
| `PLASTIC_ALERT_THRESHOLD` | `60.0` | Alert triggers at or above 60.0% estimated plastic composition. |
| `WASTE_CLASSES` | `{0: plastic, 1: other_object}` | Current two-class runtime mapping. |
| `DB_PATH` | `database/waste_segregation.db` | SQLite database location. |
| `COCO_TO_WASTE_MAP` | label dictionary in config | Heuristic mapping from source labels (e.g., bottle/bag/cover) to `plastic` or `other_object`. |

> [!NOTE]
> `WasteDetector.detect()` uses `0.20` only when no threshold is passed programmatically. The CLI passes the config value by default (`0.25`), and the dashboard passes `CONFIDENCE_THRESHOLD` explicitly.

---

## 📊 Metrics & Formulas

All metrics are **visual estimates from detections**, not physical measurements.

| Metric | Formula | Interpretation |
|---|---|---|
| **Object Count** | Number of detected/tracked objects | Discrete visible items in a frame or unique tracked items in a session. |
| **Estimated Plastic Composition** | `(plastic_count / total_count) × 100` | Object-based visual percentage of plastic detections. |
| **Plastic Visual Area Ratio** | `(sum of plastic bounding-box areas / frame area) × 100` | Spatial coverage of plastic boxes within the frame. |
| **High-plastic alert** | `composition >= PLASTIC_ALERT_THRESHOLD` and `composition > 0` | Warning state for prioritizing plastic segregation. |

> [!WARNING]
> Do **not** present these values as kilograms, mass percentage, or exact material weight. For model quality (precision/recall/mAP), use metrics produced by an actual validation/training run rather than values copied into documentation.

---

## 🗄️ Database

The SQLite layer in [`database/db.py`](database/db.py) uses **parameterized queries** throughout.

### `sessions`

Stores one row per detection session:

- `session_id`, `device_id`, `source_type`
- `start_time`, `end_time`, `status`
- `total_frames`, `total_detections`, `plastic_count`, `plastic_composition_pct`

### `detections`

Stores one row per logged detection:

- `session_id`, `device_id`, `timestamp`, `frame_number`
- `class_id`, `class_name`, `confidence`, `track_id`
- `box_x1`, `box_y1`, `box_x2`, `box_y2`
- `is_low_confidence`

The schema helper also migrates older databases by adding `device_id` columns when missing.

---

## 🧪 Dataset & Training

### Expected YOLO layout

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── data.yaml
```

Each label line uses the standard YOLO format:

```text
<class_id> <x_center> <y_center> <width> <height>
```

with normalized coordinates in `0.0–1.0`.

### Validate a dataset

```bash
python -m dataset.validate_dataset
```

The validator checks directory structure, image/label pairing, label syntax, class IDs, coordinate bounds, and class distribution.

### Build data with the scraper/synthetic generator

```bash
python -m dataset.scraper --max-web 30 --synthetic 40
```

This can fetch Wikimedia images, generate synthetic annotated samples, auto-annotate web images with the fallback YOLO model, and split data into train/val.

### Train a custom model

```bash
python -m training.train --epochs 50 --imgsz 640
```

Useful options: `--batch`, `--device`, and `--force`.

The training pipeline:

1. Validates the dataset first and stops on errors.
2. Starts from `yolov8n.pt` by default (transfer learning).
3. Trains with Ultralytics YOLO.
4. Backs up an existing `models/waste_detector.pt` unless `--force` is used.
5. Copies the best weights to `models/waste_detector.pt`.
6. Returns measured training metrics when Ultralytics provides them.

> [!IMPORTANT]
> **Alignment note:** the current runtime/config and validator use the two-class mapping `0=plastic`, `1=other_object`. However, [`dataset/data.yaml`](dataset/data.yaml), [`dataset/README.md`](dataset/README.md), and [`models/MODEL_CARD.md`](models/MODEL_CARD.md) still describe a legacy six-class scheme (`plastic`, `paper`, `cardboard`, `metal`, `glass`, `organic`). Align `data.yaml` names with your label files and `WASTE_CLASSES` before custom training.

---

## ✅ Testing

Run the full suite with:

```bash
python -m pytest -q
```

| Test file | Covers |
|---|---|
| `test_setup.py` | Base directories, config values, required structure |
| `test_detector.py` | Detector init, invalid inputs, annotation, image files, model info, label mapping |
| `test_video_processor.py` | Invalid sources, synthetic video processing, camera availability helper |
| `test_tracker.py` | IoU math, persistent IDs, new-object registration |
| `test_counter.py` | Empty/frame counts and unique-track session counting |
| `test_composition.py` | Composition edge cases and area-ratio math |
| `test_alerts.py` | Normal, triggered, and custom-threshold alert states |
| `test_segregation.py` | Bin mapping for single, multiple, unknown, and empty inputs |
| `test_database.py` | DB init, sessions, stats, SQL-injection safety, device isolation |
| `test_dataset.py` | Dataset structure, malformed labels, valid samples |
| `test_training.py` | No-data and invalid-dataset training safeguards |
| `test_scraper.py` | Scraper init, synthetic generation, splitting, pipeline |
| `test_dashboard.py` | Dashboard imports and count-rendering behavior |
| `test_error_handler.py` | Camera/model/video diagnostics and logging formatter |
| `test_integration.py` | End-to-end image and video pipelines |

---

## ⚠️ Limitations & Project Notes

- **Visual estimation only:** performance is affected by lighting, blur, occlusion, camera angle, and overlapping waste piles.
- **Heuristic label mapping:** `COCO_TO_WASTE_MAP` is intentionally broad for sensitivity to plastic-like items; review it before deployment in a specific facility.
- **Tracking is IoU-based:** the implemented tracker is a custom spatial IoU tracker, not a full ByteTrack/BoT-SORT implementation, even though older notes mention those names.
- **Low-confidence flag:** the database has an `is_low_confidence` field, but the detector currently sets it to `False`; treat a dedicated manual-verification warning as future work unless you implement it.
- **Dashboard model text:** charts/counts come from the database, but a few System/Model and KPI labels are static UI text. Verify any externally quoted accuracy/uptime numbers against real training/evaluation artifacts.
- **Legacy six-class docs:** treat the code in `app/config.py` as the current runtime source of truth; update the dataset/model-card docs when you finalize a custom training taxonomy.

---

## 📚 Documentation

| Document | Purpose |
|---|---|
| [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) | 3–5 minute Smart India Hackathon presentation and demo flow. |
| [`HACKATHON_NOTES.md`](HACKATHON_NOTES.md) | SIH technical notes and likely judge Q&A. |
| [`AGENTS.md`](AGENTS.md) | Architecture, coding rules, testing rules, and AI-assistance guidelines. |
| [`models/MODEL_CARD.md`](models/MODEL_CARD.md) | Model overview, training notes, and intended-use limitations. |
| [`dataset/README.md`](dataset/README.md) | Dataset directory layout notes. |

---

## 🤝 Development Principles

- Keep detection, analytics, segregation, database, and UI modules decoupled.
- Add type hints and docstrings to public classes/functions.
- Never invent detections, metrics, or dataset statistics.
- Run `python -m pytest -q` after meaningful changes.
- Validate datasets before training: `python -m dataset.validate_dataset`.
