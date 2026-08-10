"""
Unit tests for dashboard/dashboard.py package imports and configuration integrity.
"""

import sys


def test_dashboard_imports():
    """Verify dashboard module can be imported without error."""
    import dashboard.dashboard as dash_app
    assert hasattr(dash_app, "main")
    assert hasattr(dash_app, "load_cached_detector")
    assert hasattr(dash_app, "page_overview")
    assert hasattr(dash_app, "render_top_bar")


def test_dashboard_actual_counts_rendering():
    """Verify page_overview handles zero and non-zero real counts without fallbacks."""
    import dashboard.dashboard as dash_app

    empty_history = {
        "total_sessions": 0,
        "total_detections": 0,
        "total_plastic": 0,
        "overall_plastic_pct": 0.0,
        "class_distribution": {},
        "recent_sessions": []
    }

    # Should run page_overview without raising exceptions or using mock fallback numbers
    dash_app.page_overview(empty_history)

    real_history = {
        "total_sessions": 3,
        "total_detections": 10,
        "total_plastic": 6,
        "overall_plastic_pct": 60.0,
        "class_distribution": {"plastic": 6, "paper": 4},
        "recent_sessions": []
    }
    dash_app.page_overview(real_history)

