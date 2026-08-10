"""
Unit tests for waste_analytics/composition.py (Plastic composition module).
"""

from waste_analytics.composition import calculate_plastic_composition, calculate_plastic_area_ratio


def test_calculate_plastic_composition_zero():
    """Verify composition returns 0.0% when total count is 0."""
    res = calculate_plastic_composition(plastic_count=0, total_count=0)

    assert res["composition_percentage"] == 0.0
    assert res["formatted_percentage"] == "0.0%"
    assert res["plastic_count"] == 0
    assert res["non_plastic_count"] == 0
    assert "Visual Object Percentage" in res["metric_name"]


def test_calculate_plastic_composition_math():
    """Verify plastic composition formula math (2 plastic / 3 total = 66.7%)."""
    res = calculate_plastic_composition(plastic_count=2, total_count=3)

    assert res["composition_percentage"] == 66.7
    assert res["formatted_percentage"] == "66.7%"
    assert res["plastic_count"] == 2
    assert res["non_plastic_count"] == 1
    assert res["total_count"] == 3


def test_calculate_plastic_composition_all_plastic():
    """Verify 100% composition calculation."""
    res = calculate_plastic_composition(plastic_count=5, total_count=5)

    assert res["composition_percentage"] == 100.0
    assert res["formatted_percentage"] == "100.0%"
    assert res["non_plastic_count"] == 0


def test_calculate_plastic_area_ratio():
    """Verify plastic spatial area ratio calculation."""
    detections = [
        {"class_name": "plastic", "width": 100, "height": 100},  # 10,000 sq pixels
        {"class_name": "paper", "width": 50, "height": 50}
    ]
    # Frame area = 640 * 480 = 307,200 sq pixels
    # 10,000 / 307,200 * 100 = 3.255% -> 3.26%
    res = calculate_plastic_area_ratio(detections, frame_width=640, frame_height=480)

    assert res["area_ratio_percentage"] == 3.26
    assert res["formatted_percentage"] == "3.26%"
    assert res["plastic_box_area_pixels"] == 10000
