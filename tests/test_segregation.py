"""
Unit tests for segregation/recommender.py (SegregationRecommender module).
"""

from segregation.recommender import SegregationRecommender


def test_recommend_for_class_single():
    """Verify single class bin mapping logic."""
    recommender = SegregationRecommender()

    r_plastic = recommender.recommend_for_class("plastic")
    assert r_plastic["bin_name"] == "Blue Plastic Bin"
    assert r_plastic["bin_color"] == "#2196F3"

    r_other = recommender.recommend_for_class("other_object")
    assert r_other["bin_name"] == "Green General Waste Bin"


def test_recommend_unknown_class():
    """Verify unknown/unclassified waste maps to Green General Waste Bin."""
    recommender = SegregationRecommender()
    r_unknown = recommender.recommend_for_class("electronic_gadget_xyz")

    assert "General Waste" in r_unknown["bin_name"]


def test_recommend_multiple_detections():
    """Verify recommendations generated for multiple detected waste categories."""
    recommender = SegregationRecommender()
    detections = [
        {"class_name": "plastic"},
        {"class_name": "plastic"},
        {"class_name": "other_object"}
    ]

    recs = recommender.recommend(detections)
    assert len(recs) == 2

    rec_map = {r["class_name"]: r for r in recs}
    assert rec_map["plastic"]["count"] == 2
    assert rec_map["plastic"]["bin_name"] == "Blue Plastic Bin"
    assert rec_map["other_object"]["count"] == 1
    assert rec_map["other_object"]["bin_name"] == "Green General Waste Bin"


def test_recommend_empty():
    """Verify empty detection input returns fallback notice."""
    recommender = SegregationRecommender()
    recs = recommender.recommend([])

    assert len(recs) == 1
    assert recs[0]["bin_name"] == "No Active Recommendation"
    assert recs[0]["count"] == 0
