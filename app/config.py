"""
Central configuration module for AI-Waste-Segregation system.
Contains default threshold settings, paths, and target waste classes.
"""

from pathlib import Path

# Project Base Directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model Configuration
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "waste_detector.pt"
FALLBACK_MODEL_NAME = "yolov8n.pt"  # Lightweight model fallback
CONFIDENCE_THRESHOLD = 0.25  # High-sensitivity internal detection threshold

# Simplified 2-Class Waste Mapping
WASTE_CLASSES = {
    0: "plastic",
    1: "other_object"
}

# Mapping COCO and custom labels strictly to 2 classes: plastic (including polythene covers & containers) vs other_object
COCO_TO_WASTE_MAP = {
    # Polythene Covers, Plastic Bags, Wrappers & Pouches
    "bag": "plastic",
    "handbag": "plastic",
    "backpack": "plastic",
    "suitcase": "plastic",
    "polythene": "plastic",
    "polybag": "plastic",
    "plastic_bag": "plastic",
    "plastic_cover": "plastic",
    "cover": "plastic",
    "wrapper": "plastic",
    "pouch": "plastic",
    "packaging": "plastic",
    "film": "plastic",
    "sack": "plastic",
    "packet": "plastic",
    "tote": "plastic",
    "shopping_bag": "plastic",
    "grocery_bag": "plastic",
    "trash_bag": "plastic",
    "carry_bag": "plastic",
    "cellophane": "plastic",
    "tarp": "plastic",
    "tarpaulin": "plastic",
    "plastic_film": "plastic",
    "bubble_wrap": "plastic",
    "sheet": "plastic",
    # Plastic Containers, Bottles, Cups & Molded Plastic
    "bottle": "plastic",
    "cup": "plastic",
    "bowl": "plastic",
    "container": "plastic",
    "bucket": "plastic",
    "cell phone": "plastic",
    "keyboard": "plastic",
    "mouse": "plastic",
    "laptop": "plastic",
    "sports ball": "plastic",
    # Humans -> other_object
    "person": "other_object",
    "human": "other_object",
    "man": "other_object",
    "woman": "other_object",
    "child": "other_object",
    "people": "other_object",
    # Animals -> other_object
    "bird": "other_object",
    "cat": "other_object",
    "dog": "other_object",
    "horse": "other_object",
    "sheep": "other_object",
    "cow": "other_object",
    "elephant": "other_object",
    "bear": "other_object",
    "zebra": "other_object",
    "giraffe": "other_object",
    "animal": "other_object",
    # Trees & Plants -> other_object
    "potted plant": "other_object",
    "pottedplant": "other_object",
    "tree": "other_object",
    "plant": "other_object",
    "bush": "other_object",
    "leaf": "other_object",
    "flower": "other_object",
    # Wood & Wooden Objects -> other_object
    "wood": "other_object",
    "wooden_object": "other_object",
    "bench": "other_object",
    "chair": "other_object",
    "table": "other_object",
    "desk": "other_object",
    # Steel, Metals & Vehicles -> other_object
    "steel": "other_object",
    "metal": "other_object",
    "metal_object": "other_object",
    "can": "other_object",
    "fork": "other_object",
    "knife": "other_object",
    "spoon": "other_object",
    "scissors": "other_object",
    "iron": "other_object",
    "bar": "other_object",
    "car": "other_object",
    "truck": "other_object",
    "bus": "other_object",
    "train": "other_object",
    "motorcycle": "other_object",
    "bicycle": "other_object",
    # Food & Organic / Other Non-Plastic Objects -> other_object
    "wine glass": "other_object",
    "banana": "other_object",
    "apple": "other_object",
    "sandwich": "other_object",
    "orange": "other_object",
    "broccoli": "other_object",
    "carrot": "other_object",
    "hot dog": "other_object",
    "pizza": "other_object",
    "donut": "other_object",
    "cake": "other_object",
    "book": "other_object",
    "box": "other_object"
}

# High Plastic Composition Alert Threshold (Percentage)
PLASTIC_ALERT_THRESHOLD = 60.0

# Database Configuration
DB_PATH = BASE_DIR / "database" / "waste_segregation.db"

# Data Directories
DATASET_DIR = BASE_DIR / "dataset"
VIDEOS_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "output"
