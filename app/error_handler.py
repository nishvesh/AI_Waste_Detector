"""
Centralized Error Handler module for AI-Waste-Segregation.
Formats user-friendly, actionable 3-part error messages (What went wrong,
Why it happened, How to fix it) across camera, video, dataset, model, and database layers.
"""

from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def format_system_error(
    error_type: str,
    context_details: Optional[str] = None
) -> Dict[str, str]:
    """
    Format a 3-part actionable error report dictionary.

    Args:
        error_type (str): Type identifier of error.
        context_details (Optional[str]): Additional context details.

    Returns:
        Dict[str, str]: Dictionary containing 'what', 'why', and 'how_to_fix' keys.
    """
    key = str(error_type).lower().strip()

    if key == "camera_unavailable":
        return {
            "what": "Camera hardware device is not accessible.",
            "why": "Webcam index 0 could not be opened by OpenCV DirectShow capture driver.",
            "how_to_fix": "Ensure your camera is plugged in, camera privacy switch is ON, and no other app (e.g. Zoom/Teams/Browser) is occupying the device."
        }
    elif key == "missing_model":
        return {
            "what": "Custom trained model weights file (models/waste_detector.pt) was not found.",
            "why": "Model training has not been executed yet on custom dataset.",
            "how_to_fix": "The system automatically falls back to yolov8n.pt. To train custom weights, populate dataset/train and run: python -m training.train."
        }
    elif key == "corrupt_video":
        return {
            "what": "Unable to decode video file.",
            "why": f"Video file at '{context_details or 'path'}' is corrupted, empty, or uses an unsupported codec.",
            "how_to_fix": "Ensure the video uses standard H.264 MP4 or AVI encoding and is not 0 bytes."
        }
    elif key == "invalid_image":
        return {
            "what": "Image file could not be read or decoded.",
            "why": f"File '{context_details or 'path'}' is corrupted, empty, or unsupported.",
            "how_to_fix": "Please provide a valid image file with extension .jpg, .png, .jpeg, or .webp."
        }
    elif key == "database_error":
        return {
            "what": "Database transaction failed.",
            "why": f"SQLite write/read error occurred: {context_details or 'database locked or write permission denied'}.",
            "how_to_fix": "Verify that database directory permissions are writeable and database/waste_segregation.db is not locked by another process."
        }
    else:
        return {
            "what": f"System error occurred: {error_type}",
            "why": context_details or "Unspecified execution failure.",
            "how_to_fix": "Check application console logs for stack trace details."
        }


def log_and_format_error(error_type: str, context_details: Optional[str] = None) -> Dict[str, str]:
    """Log error to console and return formatted 3-part dictionary."""
    err = format_system_error(error_type, context_details)
    logger.error(f"[X] ERROR: {err['what']} | WHY: {err['why']} | FIX: {err['how_to_fix']}")
    return err
