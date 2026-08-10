"""
Configurable Alert System for AI-Waste-Segregation.
Triggers visual alert notifications when plastic composition percentage
exceeds configurable thresholds (default 60%).
"""

from typing import Dict, Any
import logging
from app.config import PLASTIC_ALERT_THRESHOLD

logger = logging.getLogger(__name__)


def check_plastic_alert(
    composition_pct: float,
    threshold: float = PLASTIC_ALERT_THRESHOLD
) -> Dict[str, Any]:
    """
    Check whether plastic composition exceeds alert threshold and generate notification payload.

    Args:
        composition_pct (float): Current estimated plastic composition percentage.
        threshold (float): Configurable alert threshold percentage.

    Returns:
        Dict[str, Any]: Alert notification details dictionary.
    """
    pct = round(max(0.0, min(100.0, float(composition_pct))), 1)
    thresh = round(max(0.0, min(100.0, float(threshold))), 1)

    is_triggered = (pct >= thresh) and (pct > 0.0)

    if is_triggered:
        return {
            "alert_triggered": True,
            "alert_title": "HIGH PLASTIC CONTENT",
            "severity": "WARNING",
            "threshold": thresh,
            "current_value": pct,
            "message": f"High plastic ratio detected: {pct:.1f}% exceeds alert threshold ({thresh:.1f}%).",
            "recommended_action": "Prioritize plastic segregation and route items to designated Plastic Recycling Bins.",
            "disclaimer": "Visual estimation metric only. Not a medical, legal, or environmental guarantee."
        }
    else:
        return {
            "alert_triggered": False,
            "alert_title": "NORMAL WASTE DISTRIBUTION",
            "severity": "NORMAL",
            "threshold": thresh,
            "current_value": pct,
            "message": f"Plastic ratio ({pct:.1f}%) is within normal operating threshold (< {thresh:.1f}%).",
            "recommended_action": "Follow standard multi-stream waste segregation practices.",
            "disclaimer": "Visual estimation metric only. Not a medical, legal, or environmental guarantee."
        }
