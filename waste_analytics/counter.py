"""
Analytics Object Counter module for AI-Waste-Segregation.
Computes per-frame object counts, plastic vs non-plastic breakdown,
total object totals, and maintains persistent unique object tracking sessions.
"""

from typing import List, Dict, Any, Set
import logging
from app.config import WASTE_CLASSES

logger = logging.getLogger(__name__)


class ObjectCounter:
    """
    Computes per-frame waste object counts, class distribution breakdowns,
    and persistent session object counts using tracking IDs.
    """

    def __init__(self) -> None:
        """Initialize ObjectCounter and reset session tracking state."""
        self.reset_session()

    def reset_session(self) -> None:
        """Reset persistent session counting state."""
        self.seen_track_ids: Set[int] = set()
        self.session_counts: Dict[str, int] = {cname: 0 for cname in WASTE_CLASSES.values()}
        self.session_counts["unknown"] = 0
        self.session_total_count: int = 0

    def count_frame(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate discrete object counts for a single frame.

        Args:
            detections (List[Dict[str, Any]]): List of detections from WasteDetector.

        Returns:
            Dict[str, Any]: Per-frame counting summary dictionary.
        """
        counts: Dict[str, int] = {"plastic": 0, "other_object": 0}

        if not detections:
            return {
                "class_counts": counts,
                "plastic_count": 0,
                "other_count": 0,
                "non_plastic_count": 0,
                "total_count": 0
            }

        for det in detections:
            cname = str(det.get("class_name", "other_object")).lower()
            if cname == "plastic":
                counts["plastic"] += 1
            else:
                counts["other_object"] += 1

        plastic_count = counts["plastic"]
        other_count = counts["other_object"]
        total_count = plastic_count + other_count

        return {
            "class_counts": counts,
            "plastic_count": plastic_count,
            "other_count": other_count,
            "non_plastic_count": other_count,
            "total_count": total_count
        }

    def update_session(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Update persistent session counts based on unique tracking IDs.
        If tracking IDs are absent, falls back to frame counting.

        Args:
            detections (List[Dict[str, Any]]): Detections containing optional 'track_id'.

        Returns:
            Dict[str, Any]: Cumulative session counts summary dictionary.
        """
        if not detections:
            plastic = self.session_counts.get("plastic", 0)
            tot = self.session_total_count
            return {
                "session_counts": dict(self.session_counts),
                "plastic_count": plastic,
                "non_plastic_count": tot - plastic,
                "total_count": tot,
                "unique_objects": len(self.seen_track_ids)
            }

        for det in detections:
            track_id = det.get("track_id")
            cname = str(det.get("class_name", "unknown")).lower()
            target_key = cname if cname in self.session_counts else "unknown"

            if track_id is not None:
                # Count object only once if unique tracking ID seen for first time
                if track_id not in self.seen_track_ids:
                    self.seen_track_ids.add(track_id)
                    self.session_counts[target_key] += 1
                    self.session_total_count += 1
            else:
                # Without tracking ID, update total frame count
                pass

        plastic_count = self.session_counts.get("plastic", 0)
        tot_count = self.session_total_count
        non_plastic_count = tot_count - plastic_count

        return {
            "session_counts": dict(self.session_counts),
            "plastic_count": plastic_count,
            "non_plastic_count": non_plastic_count,
            "total_count": tot_count,
            "unique_objects": len(self.seen_track_ids)
        }
