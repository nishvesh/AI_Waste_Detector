"""
Unit tests for app/error_handler.py (Error Handling module).
"""

from app.error_handler import format_system_error, log_and_format_error


def test_format_system_error_camera():
    """Verify camera unavailable error provides 3-part diagnosis and resolution steps."""
    err = format_system_error("camera_unavailable")
    assert "what" in err
    assert "why" in err
    assert "how_to_fix" in err
    assert "Camera hardware device" in err["what"]
    assert "Zoom/Teams/Browser" in err["how_to_fix"]


def test_format_system_error_missing_model():
    """Verify missing model error explains fallback behavior and fix instructions."""
    err = format_system_error("missing_model")
    assert "models/waste_detector.pt" in err["what"]
    assert "yolov8n.pt" in err["how_to_fix"]


def test_format_system_error_corrupt_video():
    """Verify corrupt video error formats path context details."""
    err = format_system_error("corrupt_video", context_details="videos/bad.mp4")
    assert "videos/bad.mp4" in err["why"]
    assert "MP4 or AVI" in err["how_to_fix"]



def test_log_and_format_error():
    """Verify log_and_format_error returns complete error payload."""
    err = log_and_format_error("database_error", context_details="permission denied")
    assert err["what"] == "Database transaction failed."
    assert "permission denied" in err["why"]
