# Smart India Hackathon (SIH) — 3-to-5 Minute Presentation & Demo Script

## Project Title
**AI-Based Plastic & Polyethylene Waste Detection and Segregation System**  
**Domain**: Clean & Green Technology

---

## ⏱️ Minute-by-Minute Presentation Flow

### 0:00 – 1:00 | Problem Statement & Solution Overview
- **Speaker**: "Respected Judges, improper waste segregation is one of the biggest challenges in municipal sanitation and recycling efficiency. Manual sorting is slow, hazardous, and inaccurate."
- **Speaker**: "To solve this, we built an AI-Powered Waste Intelligence System using computer vision and deep learning. Our system detects waste items in real time, classifies them into 6 material streams (specifically targeting plastic/polyethylene), tracks objects to prevent double-counting, computes an object-based plastic visual composition percentage, and recommends the exact disposal bin."

---

### 1:00 – 2:30 | Live System Demonstration (Streamlit Web Dashboard)
- **Action**: Launch the dashboard by running `streamlit run dashboard/dashboard.py`.
- **Speaker**: "Here is our interactive Streamlit application designed for municipal operators and judges."
- **Point to 10-Second Workflow Banner**:
  `INPUT ➔ AI DETECTION ➔ ANALYSIS ➔ SEGREGATION ACTION`
- **Action**: Select **"📷 Live Webcam"** or **"🖼️ Upload Image"** from the left sidebar and load a test image containing plastic bottles, paper, and metal cans.
- **Show Live Feed**:
  - Point to real-time **Bounding Boxes** around detected items.
  - Point to **Class Labels & Confidence Scores** (e.g. `Plastic #1 (94.2%)`).
  - Point to **Tracking IDs** showing persistent object tracking across video frames.

---

### 2:30 – 3:30 | Real-Time Analytics, Plastic Composition & Segregation Bins
- **Speaker**: "Notice the Real-Time Analytics Panel on the right:"
  - **KPI Cards Grid**: Shows exact counts for Plastic, Paper, Cardboard, Metal, Glass, Organic, and Total Objects.
  - **Estimated Plastic Composition**: Point to `Estimated Plastic Composition: 63.6% (Object-Based Visual Estimate)`.
  - **Alert Banner**: Highlight the **"🚨 HIGH PLASTIC CONTENT ALERT"** triggered when plastic composition exceeds the 60% threshold.
  - **Segregation Action Cards**: Show color-coded bin recommendations:
    - 🔵 `Plastic → Plastic Waste Bin (Blue)`
    - 🟡 `Paper → Paper Waste Bin (Yellow)`
    - ⚪ `Metal → Metal Waste Bin (Grey)`

---

### 3:30 – 4:30 | Historical Persistence & Plotly Analytics
- **Action**: Click on the **"📜 Session History"** tab and **"📊 Waste Analytics"** tab.
- **Speaker**: "All detection sessions persist safely in a local SQLite relational database (`waste_segregation.db`)."
- **Show Interactive Charts**:
  - Show the **Plotly Pie Chart** depicting overall categorical waste distribution.
  - Show the **Plotly Session Bar Chart** comparing plastic composition trends over time.

---

### 4:30 – 5:00 | Scalability, Future Scope & Conclusion
- **Speaker**: "Our modular software architecture can be deployed on edge hardware (Raspberry Pi/NVIDIA Jetson) and integrated with IoT smart-bin controllers to trigger pneumatic actuators that route physical waste items into the correct compartments automatically."
- **Speaker**: "Thank you! We are open to your questions."

---

## 🛠️ Quick Commands to Prepare Demo
```bash
# 1. Run unit test suite
python -m pytest

# 2. Start Streamlit web app
streamlit run dashboard/dashboard.py
```
