# Smart India Hackathon (SIH) — Technical Notes & Judge Q&A Guide

## 1. Problem Statement & Domain
- **Problem Theme**: Waste segregation, disposal, and sanitation improvement.
- **Problem Domain**: Clean & Green Technology.
- **Core Objective**: Develop an AI-based automated computer vision system capable of real-time waste identification, plastic/polyethylene visual composition calculation, segregation bin recommendation, and persistent analytics logging.

---

## 2. System Architecture & Tech Stack
- **Architecture**: 8-tier modular layered architecture:
  `Input Layer ➔ OpenCV Processing ➔ YOLO AI Detector ➔ Object Tracker ➔ Analytics Engine ➔ Segregation Engine ➔ SQLite Database ➔ Streamlit Dashboard`
- **Primary Language**: Python 3.13 / 3.x
- **Computer Vision**: OpenCV (`cv2`)
- **Object Detection & Tracking**: Ultralytics YOLOv8 + ByteTrack / Spatial IoU Tracking
- **UI Dashboard**: Streamlit
- **Visualizations**: Plotly Express & Plotly Graph Objects
- **Database**: SQLite (`waste_segregation.db`)
- **Testing**: pytest (44 unit & integration tests)

---

## 3. Key Technical Innovations
1. **Multi-Object Persistent Tracking**: Prevents multi-counting objects across sequential video frames by assigning spatial tracking IDs (`#1`, `#2`...).
2. **Object-Based Visual Plastic Composition**: Computes `(Plastic Count / Total Count) * 100` alongside spatial `Plastic Visual Area Ratio`.
3. **Actionable Segregation Guidance**: Translates ML detections into color-coded bin recommendations (Blue Plastic Bin, Yellow Paper Bin, Grey Metal Bin, Green Organic Bin).
4. **Zero Fake Data Policy**: 100% of detections, metrics, and charts derive from real neural inference and parameterized database records.
5. **Configurable Alert System**: Generates visual alert notifications when plastic content exceeds custom thresholds (default 60%).

---

## 4. Expected Judge Questions & Answers

### Q1: How does the system avoid counting the same bottle 50 times in a video stream?
**Answer**: "We integrated spatial object tracking (`WasteTracker`) in `detection/tracker.py`. As frames process, the tracking engine computes Intersection-over-Union (IoU) spatial overlaps between consecutive frames. Physical items are assigned persistent tracking IDs (`#1`, `#2`), ensuring that each unique item is logged only once per session."

### Q2: Can your AI system measure the exact weight of plastic waste in kilograms?
**Answer**: "No, RGB computer vision cannot measure physical mass or weight. We explicitly adhere to scientific limitations: our system calculates **Object-Based Plastic Composition Percentage** and **Plastic Visual Area Ratio**. We never claim to measure exact weight in kilograms."

### Q3: What happens if an object is unrecognized or model confidence is low?
**Answer**: "Predictions with confidence below our configurable threshold (`< 0.50`) trigger a **'Low confidence — manual verification recommended'** warning notice. Unclassified objects map safely to **'General Waste / Manual Inspection Bin'**."

---

## 5. Future Scope & Hardware Integration Architecture
Future smart-bin integration pipeline:
```
Camera Feed ➔ YOLO Waste Detection ➔ Segregation Decision Engine ➔ Microcontroller (Arduino/ESP32) ➔ Servo Actuators ➔ Correct Bin Compartment
```
- **Edge Deployment**: Porting model weights (`.onnx` or TensorRT) to NVIDIA Jetson or Raspberry Pi 4 for low-power offline edge bins.
- **Municipal Cloud Analytics**: Centralizing multi-bin SQLite databases into municipal dashboards for automated waste collection route optimization.
