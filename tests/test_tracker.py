"""
Unit tests for detection/tracker.py (WasteTracker & IoU module).
"""

from detection.tracker import WasteTracker, compute_iou


def test_compute_iou():
    """Verify IoU overlap calculations."""
    boxA = [0, 0, 100, 100]
    boxB = [0, 0, 100, 100]
    boxC = [200, 200, 300, 300]
    boxD = [50, 0, 150, 100]  # 50% overlap with boxA

    assert compute_iou(boxA, boxB) == 1.0
    assert compute_iou(boxA, boxC) == 0.0
    assert 0.30 < compute_iou(boxA, boxD) < 0.40


def test_waste_tracker_persistent_id():
    """Verify WasteTracker maintains the same tracking ID across continuous frame movement."""
    tracker = WasteTracker()

    # Frame 1: Object at [100, 100, 200, 200]
    dets1 = [{"class_name": "plastic", "box": [100, 100, 200, 200], "confidence": 0.9}]
    tracked1 = tracker.update(dets1)
    assert len(tracked1) == 1
    assert tracked1[0]["track_id"] == 1

    # Frame 2: Object shifts slightly to [105, 105, 205, 205] (high IoU overlap)
    dets2 = [{"class_name": "plastic", "box": [105, 105, 205, 205], "confidence": 0.88}]
    tracked2 = tracker.update(dets2)
    assert len(tracked2) == 1
    assert tracked2[0]["track_id"] == 1  # ID should persist as 1!

    # Frame 3: Object shifts slightly to [110, 110, 210, 210]
    dets3 = [{"class_name": "plastic", "box": [110, 110, 210, 210], "confidence": 0.87}]
    tracked3 = tracker.update(dets3)
    assert len(tracked3) == 1
    assert tracked3[0]["track_id"] == 1  # Still ID 1!


def test_waste_tracker_new_object():
    """Verify WasteTracker assigns a new track ID when a new distinct object appears."""
    tracker = WasteTracker()

    # Frame 1: Object 1 (Plastic) at top-left
    dets1 = [{"class_name": "plastic", "box": [10, 10, 50, 50], "confidence": 0.9}]
    tracked1 = tracker.update(dets1)
    assert tracked1[0]["track_id"] == 1

    # Frame 2: Object 1 remains, Object 2 (Paper) enters at bottom-right
    dets2 = [
        {"class_name": "plastic", "box": [12, 12, 52, 52], "confidence": 0.9},
        {"class_name": "paper", "box": [400, 400, 500, 500], "confidence": 0.85}
    ]
    tracked2 = tracker.update(dets2)
    assert len(tracked2) == 2

    # Map results by class
    t_map = {t["class_name"]: t["track_id"] for t in tracked2}
    assert t_map["plastic"] == 1
    assert t_map["paper"] == 2
