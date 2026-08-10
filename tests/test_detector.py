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


