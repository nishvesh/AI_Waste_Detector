"""
Unit tests for waste_analytics/counter.py (ObjectCounter module).
"""

from waste_analytics.counter import ObjectCounter


def test_count_frame_empty():
    """Verify count_frame returns zero counts when given empty detection list."""
    counter = ObjectCounter()
    summary = counter.count_frame([])

    assert summary["plastic_count"] == 0
    assert summary["non_plastic_count"] == 0
    assert summary["total_count"] == 0
    assert summary["class_counts"]["plastic"] == 0
    assert summary["class_counts"]["other_object"] == 0


def test_count_frame_waste():
    """Verify per-frame counting calculates exact class counts and plastic totals."""
    counter = ObjectCounter()
    detections = [
        {"class_name": "plastic", "confidence": 0.90},
        {"class_name": "plastic", "confidence": 0.85},
        {"class_name": "other_object", "confidence": 0.75},
        {"class_name": "other_object", "confidence": 0.60},
        {"class_name": "unknown_item", "confidence": 0.55}
    ]

    summary = counter.count_frame(detections)

    assert summary["plastic_count"] == 2
    assert summary["class_counts"]["plastic"] == 2
    assert summary["class_counts"]["other_object"] == 3
    assert summary["non_plastic_count"] == 3
    assert summary["total_count"] == 5


def test_update_session_with_tracking_ids():
    """Verify unique tracking IDs prevent multi-counting across continuous video frames."""
    counter = ObjectCounter()

    # Frame 1: Object 1 (plastic) and Object 2 (paper) appear
    frame1_dets = [
        {"class_name": "plastic", "track_id": 1},
        {"class_name": "paper", "track_id": 2}
    ]
    s1 = counter.update_session(frame1_dets)
    assert s1["total_count"] == 2
    assert s1["plastic_count"] == 1
    assert s1["unique_objects"] == 2

    # Frame 2 to 10: Same physical Object 1 and Object 2 remain in frame
    for _ in range(9):
        s_loop = counter.update_session(frame1_dets)

    # Session totals should STILL be 2 unique objects (not 20!)
    assert s_loop["total_count"] == 2
    assert s_loop["plastic_count"] == 1
    assert s_loop["unique_objects"] == 2

    # Frame 11: Object 3 (plastic) appears
    frame11_dets = [
        {"class_name": "plastic", "track_id": 1},
        {"class_name": "paper", "track_id": 2},
        {"class_name": "plastic", "track_id": 3}
    ]
    s11 = counter.update_session(frame11_dets)
    assert s11["total_count"] == 3
    assert s11["plastic_count"] == 2
    assert s11["unique_objects"] == 3
