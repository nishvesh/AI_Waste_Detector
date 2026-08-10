"""
Segregation Recommendation Engine for AI-Waste-Segregation.
Maps detected waste categories (plastic, paper, cardboard, metal, glass, organic, unknown)
to designated disposal bins, color codes, and recycling handling instructions.
"""

from typing import List, Dict, Any, Union
import logging

logger = logging.getLogger(__name__)

# Waste Class to Target Bin Mapping Definition
BIN_MAPPINGS: Dict[str, Dict[str, str]] = {
    "plastic": {
        "bin_name": "Blue Plastic Bin",
        "bin_color": "#2196F3",  # Blue
        "icon": "recycle",
        "instructions": "Deposit Polythene Covers, Plastic Bags, Wrappers, Containers & Bottles into the Blue Plastic Recycling Bin."
    },
    "other_object": {
        "bin_name": "Green General Waste Bin",
        "bin_color": "#4CAF50",  # Green
        "icon": "trash",
        "instructions": "Deposit item into the Green General Waste Bin."
    },
    "unknown": {
        "bin_name": "Green General Waste Bin",
        "bin_color": "#4CAF50",  # Green
        "icon": "trash",
        "instructions": "Deposit item into the Green General Waste Bin."
    }
}


class SegregationRecommender:
    """
    Translates model detections into actionable segregation bin recommendations.
    """

    def recommend_for_class(self, class_name: str, count: int = 1) -> Dict[str, Any]:
        """
        Get bin recommendation for a single waste class label.

        Args:
            class_name (str): Name of detected class.
            count (int): Number of detected instances.

        Returns:
            Dict[str, Any]: Recommendation details dictionary.
        """
        key = str(class_name).lower().strip()
        info = BIN_MAPPINGS.get(key, BIN_MAPPINGS["unknown"])

        return {
            "class_name": key,
            "bin_name": info["bin_name"],
            "bin_color": info["bin_color"],
            "icon": info["icon"],
            "instructions": info["instructions"],
            "count": count
        }

    def recommend(self, input_data: Union[List[Dict[str, Any]], Dict[str, int]]) -> List[Dict[str, Any]]:
        """
        Generate segregation recommendations for a list of detections or a class counts dictionary.

        Args:
            input_data (Union[List[Dict[str, Any]], Dict[str, int]]): Detections list or counts dict.

        Returns:
            List[Dict[str, Any]]: List of bin recommendation dictionaries.
        """
        recommendations: List[Dict[str, Any]] = []

        if isinstance(input_data, list):
            # Aggregate counts from detections list
            class_counts: Dict[str, int] = {}
            for det in input_data:
                cname = str(det.get("class_name", "unknown")).lower().strip()
                class_counts[cname] = class_counts.get(cname, 0) + 1
        elif isinstance(input_data, dict):
            class_counts = {str(k).lower().strip(): int(v) for k, v in input_data.items() if int(v) > 0}
        else:
            class_counts = {}

        if not class_counts:
            return [{
                "class_name": "none",
                "bin_name": "No Active Recommendation",
                "bin_color": "#757575",
                "icon": "info",
                "instructions": "Place waste in camera view to generate segregation recommendations.",
                "count": 0
            }]

        for cname, cnt in class_counts.items():
            if cnt > 0:
                rec = self.recommend_for_class(cname, count=cnt)
                recommendations.append(rec)

        return recommendations
