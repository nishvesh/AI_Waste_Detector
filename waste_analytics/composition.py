"""
Analytics Composition Engine for AI-Waste-Segregation.
Calculates object-based visual plastic composition percentages and spatial area ratios.
Enforces approved visual estimation terminology and scientific constraints.
"""

from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


def calculate_plastic_composition(plastic_count: int, total_count: int) -> Dict[str, Any]:
    """
    Calculate Estimated Plastic Composition percentage based on discrete object counts.

    Formula:
        (Plastic Object Count / Total Object Count) * 100

    Args:
        plastic_count (int): Number of detected plastic objects.
        total_count (int): Total number of detected waste objects.

    Returns:
        Dict[str, Any]: Structured plastic composition dictionary.
    """
    plastic_count = max(0, plastic_count)
    total_count = max(0, total_count)
    non_plastic_count = max(0, total_count - plastic_count)

    if total_count == 0:
        composition_pct = 0.0
    else:
        composition_pct = round((plastic_count / float(total_count)) * 100.0, 1)

    # Bound percentage strictly between 0.0 and 100.0
    composition_pct = min(100.0, max(0.0, composition_pct))

    return {
        "metric_name": "Estimated Plastic Composition (Visual Object Percentage)",
        "composition_percentage": composition_pct,
        "formatted_percentage": f"{composition_pct:.1f}%",
        "plastic_count": plastic_count,
        "non_plastic_count": non_plastic_count,
        "total_count": total_count,
        "estimation_type": "Object-Based Visual Estimate (Non-Mass)"
    }


def calculate_plastic_area_ratio(
    detections: List[Dict[str, Any]],
    frame_width: int = 640,
    frame_height: int = 480
) -> Dict[str, Any]:
    """
    Calculate Plastic Visual Area Ratio based on bounding box pixels relative to frame area.

    Args:
        detections (List[Dict[str, Any]]): List of detections containing class_name and box/width/height.
        frame_width (int): Frame width in pixels.
        frame_height (int): Frame height in pixels.

    Returns:
        Dict[str, Any]: Structured area ratio dictionary.
    """
    frame_area = float(frame_width * frame_height) if (frame_width > 0 and frame_height > 0) else 307200.0
    total_plastic_box_area = 0.0

    if detections:
        for det in detections:
            cname = str(det.get("class_name", "")).lower()
            if cname == "plastic":
                w = det.get("width", 0)
                h = det.get("height", 0)
                if w <= 0 or h <= 0:
                    box = det.get("box", [0, 0, 0, 0])
                    w = max(0, box[2] - box[0])
                    h = max(0, box[3] - box[1])
                total_plastic_box_area += float(w * h)

    area_ratio = round((total_plastic_box_area / frame_area) * 100.0, 2)
    area_ratio = min(100.0, max(0.0, area_ratio))

    return {
        "metric_name": "Plastic Visual Area Ratio (Spatial Coverage)",
        "area_ratio_percentage": area_ratio,
        "formatted_percentage": f"{area_ratio:.2f}%",
        "plastic_box_area_pixels": int(total_plastic_box_area),
        "frame_area_pixels": int(frame_area),
        "estimation_type": "Spatial Visual Area Ratio (Non-Mass)"
    }
