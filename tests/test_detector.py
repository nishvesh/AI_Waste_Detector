"""
Unit tests for detection/detector.py (WasteDetector module).
"""

import numpy as np
from detection.detector import WasteDetector

def test_detector_init_missing_model():
    """Verify that WasteDetector handles non-existent custom model paths by falling back."""
    detector = WasteDetector(model_path="non_existent_path/fake_model.pt")
    # Should fall back to yolov8n.pt or handle gracefully
    assert detector is not None
    assert detector.is_custom_model is False

def test_detector_invalid_inputs():
    """Verify detector returns empty list when given invalid or empty frames."""
    detector = WasteDetector()
    
    # None frame
    assert detector.detect(None) == []
    
    # Empty numpy array
    assert detector.detect(np.array([])) == []
    
    # Invalid data type
    assert detector.detect("not_an_image") == [] # type: ignore

def test_detector_annotate_frame_invalid():
    """Verify frame annotation utility handles invalid frame inputs gracefully."""
    detector = WasteDetector()
    
    # None frame
    assert detector.annotate_frame(None, []) is None
    
    # Valid frame but empty detections
    blank_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = detector.annotate_frame(blank_frame, [])
    assert annotated is not None
    assert annotated.shape == (100, 100, 3)

def test_detect_image_file(tmp_path):
    """Verify detect_image_file loads, infers, annotates, and saves image files correctly."""
    import cv2
    detector = WasteDetector()

    # Create a temporary test image
    test_img_path = tmp_path / "test_waste.jpg"
    out_img_path = tmp_path / "annotated_test_waste.jpg"

    dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(test_img_path), dummy_image)

    # Test non-existent file
    annotated, detections = detector.detect_image_file("non_existent_file.jpg")
    assert annotated is None
    assert detections == []

    # Test valid image file
    annotated, detections = detector.detect_image_file(str(test_img_path), output_path=str(out_img_path))
    assert annotated is not None
    assert isinstance(detections, list)
    assert out_img_path.exists()


def test_detector_model_info():
    """Verify get_model_info returns structured dictionary describing model status and classes."""
    detector = WasteDetector()
    info = detector.get_model_info()

    assert isinstance(info, dict)
    assert "model_path" in info
    assert "is_custom_model" in info
    assert "confidence_threshold" in info
    assert "classes" in info
    assert info["confidence_threshold"] == 0.25

    # Test load_model on non-existent file
    success = detector.load_model("non_existent_weights.pt")
    assert success is False


def test_coco_to_waste_mapping_distractors():
    """Verify that humans, animals, trees, wood, steel, and background objects map to other_object category."""
    from app.config import COCO_TO_WASTE_MAP

    # Target plastic mappings
    assert COCO_TO_WASTE_MAP["bag"] == "plastic"
    assert COCO_TO_WASTE_MAP["handbag"] == "plastic"
    assert COCO_TO_WASTE_MAP["bottle"] == "plastic"
    assert COCO_TO_WASTE_MAP["polythene"] == "plastic"
    assert COCO_TO_WASTE_MAP["polybag"] == "plastic"
    assert COCO_TO_WASTE_MAP["plastic_cover"] == "plastic"
    assert COCO_TO_WASTE_MAP["wrapper"] == "plastic"
    assert COCO_TO_WASTE_MAP["pouch"] == "plastic"
    assert COCO_TO_WASTE_MAP["packet"] == "plastic"
    assert COCO_TO_WASTE_MAP["grocery_bag"] == "plastic"
    assert COCO_TO_WASTE_MAP["trash_bag"] == "plastic"
    assert COCO_TO_WASTE_MAP["cellophane"] == "plastic"
    assert COCO_TO_WASTE_MAP["bubble_wrap"] == "plastic"

    # Distractor mappings -> other_object
    # Humans
    assert COCO_TO_WASTE_MAP["person"] == "other_object"
    assert COCO_TO_WASTE_MAP["human"] == "other_object"
    # Animals
    assert COCO_TO_WASTE_MAP["dog"] == "other_object"
    assert COCO_TO_WASTE_MAP["cat"] == "other_object"
    assert COCO_TO_WASTE_MAP["bird"] == "other_object"
    # Trees & Plants
    assert COCO_TO_WASTE_MAP["potted plant"] == "other_object"
    assert COCO_TO_WASTE_MAP["tree"] == "other_object"
    # Wood
    assert COCO_TO_WASTE_MAP["wood"] == "other_object"
    assert COCO_TO_WASTE_MAP["bench"] == "other_object"
    # Steel & Metal
    assert COCO_TO_WASTE_MAP["steel"] == "other_object"
    assert COCO_TO_WASTE_MAP["metal"] == "other_object"
    assert COCO_TO_WASTE_MAP["can"] == "other_object"



