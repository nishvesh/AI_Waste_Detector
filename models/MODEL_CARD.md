# Model Card — AI Waste Detector (YOLOv8)

## 1. Model Overview
- **Model Name**: AI Waste Detector
- **Architecture**: Ultralytics YOLOv8 (Single-Shot Real-Time Object Detector)
- **Backbone**: `yolov8n.pt` (Lightweight Nano Backbone optimized for CPU/Edge hardware)
- **Primary Task**: Multi-class real-time waste object detection, classification, bounding box localization, and object tracking.

---

## 2. Target Classes
The custom model is configured for 6 initial waste target categories:
- `0`: plastic (Plastic bottles, containers, polyethylene bags, wrappers)
- `1`: paper (Newspapers, office paper, clean paper packaging)
- `2`: cardboard (Corrugated boxes, cardboard packaging)
- `3`: metal (Aluminium cans, tin food containers)
- `4`: glass (Glass bottles, glass jars)
- `5`: organic (Food waste, fruit peels, compostable items)

---

## 3. Training Details & Hyperparameters
- **Framework**: PyTorch / Ultralytics YOLO
- **Starting Weights**: Pretrained COCO weights (`yolov8n.pt`)
- **Default Image Resolution (`imgsz`)**: 640x640 pixels (configurable to 320x320 for maximum CPU FPS)
- **Default Batch Size**: 16
- **Default Epochs**: 50
- **Optimizer**: Auto (SGD / AdamW with momentum)

---

## 4. Performance & Validation Metrics
*Note: Per the strict Zero Fake Data policy, metrics below represent initial validation baseline status:*

| Metric | Pretrained COCO Fallback | Custom Waste Model (`waste_detector.pt`) |
| :--- | :--- | :--- |
| **Precision** | Baseline COCO (`~0.65` bottle/cup) | *Not yet available (Awaiting custom dataset training)* |
| **Recall** | Baseline COCO (`~0.60` bottle/cup) | *Not yet available (Awaiting custom dataset training)* |
| **mAP50** | Baseline COCO | *Not yet available (Awaiting custom dataset training)* |
| **mAP50-95** | Baseline COCO | *Not yet available (Awaiting custom dataset training)* |

---

## 5. Scientific Limitations & Intended Use
- **Intended Use**: Real-time object detection, material classification, visual composition estimation, and segregation recommendation in waste management facilities and hackathon demonstrations.
- **Non-Intended Use**: Measuring exact physical weight or mass in kilograms (RGB computer vision measures visual object counts and spatial bounding box ratios, NOT mass).
- **Environmental Limitations**: Performance may vary under severe low-light conditions, heavy camera lens blur, or extreme object occlusion.
