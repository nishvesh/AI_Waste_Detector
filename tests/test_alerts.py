"""
Unit tests for waste_analytics/alerts.py (Alert System module).
"""

from waste_analytics.alerts import check_plastic_alert


def test_check_plastic_alert_normal():
    """Verify alert is not triggered when plastic ratio is below threshold."""
    res = check_plastic_alert(composition_pct=30.0, threshold=60.0)

    assert res["alert_triggered"] is False
    assert res["severity"] == "NORMAL"
    assert "NORMAL WASTE DISTRIBUTION" in res["alert_title"]


def test_check_plastic_alert_triggered():
    """Verify alert triggers when plastic composition exceeds default 60% threshold."""
    res = check_plastic_alert(composition_pct=75.0, threshold=60.0)

    assert res["alert_triggered"] is True
    assert res["severity"] == "WARNING"
    assert res["alert_title"] == "HIGH PLASTIC CONTENT"
    assert "Prioritize plastic segregation" in res["recommended_action"]
    assert "Not a medical, legal, or environmental guarantee" in res["disclaimer"]


def test_check_plastic_alert_custom_threshold():
    """Verify alert system respects custom threshold parameters."""
    res_below = check_plastic_alert(composition_pct=35.0, threshold=40.0)
    assert res_below["alert_triggered"] is False

    res_above = check_plastic_alert(composition_pct=45.0, threshold=40.0)
    assert res_above["alert_triggered"] is True
    assert res_above["threshold"] == 40.0
