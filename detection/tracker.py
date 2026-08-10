"""
Object Tracking Engine for AI-Waste-Segregation.
Provides multi-object tracking across sequential video frames using ByteTrack
or IoU (Intersection-over-Union) fallback tracking to maintain persistent object IDs.
"""

from typing import List, Dict, Any, Tuple, Optional
import logging
import numpy as np

logger = logging.getLogger(__name__)


def compute_iou(boxA: List[int], boxB: List[int]) -> float:
    """
    Compute Intersection-over-Union (IoU) overlap ratio between two bounding boxes [x1, y1, x2, y2].

    Args:
        boxA (List[int]): Bounding box A [x1, y1, x2, y2].
        boxB (List[int]): Bounding box B [x1, y1, x2, y2].

    Returns:
        float: IoU overlap value between 0.0 and 1.0.
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    if inter_area == 0:
        return 0.0

    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = inter_area / float(boxA_area + boxB_area - inter_area)
    return round(iou, 4)


class WasteTracker:
    """
    Maintains persistent tracking IDs (ID #1, #2, #3...) across video frames
    to prevent multi-counting the same physical waste object across multiple frames.
    """

    def __init__(self, iou_threshold: float = 0.30, max_disappeared: int = 15) -> None:
        """
        Initialize WasteTracker.

        Args:
            iou_threshold (float): Minimum IoU overlap to consider boxes matching the same object.
            max_disappeared (int): Max consecutive frames an object can be missing before ID expires.
        """
        self.iou_threshold = iou_threshold
        self.max_disappeared = max_disappeared
        self.next_track_id = 1
        
        # Internal state: {track_id: {"box": [x1,y1,x2,y2], "class_name": str, "disappeared": int}}
        self.tracked_objects: Dict[int, Dict[str, Any]] = {}

    def reset(self) -> None:
        """Reset internal tracker state."""
        self.next_track_id = 1
        self.tracked_objects.clear()

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process detections for current frame, assign tracking IDs, and update persistent tracks.

        Args:
            detections (List[Dict[str, Any]]): List of raw frame detections from WasteDetector.

        Returns:
            List[Dict[str, Any]]: Detections list with updated 'track_id' fields attached.
        """
        if not detections:
            # Increment disappearance counter for all active tracks
            expired_ids = []
            for tid, track in self.tracked_objects.items():
                track["disappeared"] += 1
                if track["disappeared"] > self.max_disappeared:
                    expired_ids.append(tid)
            for tid in expired_ids:
                del self.tracked_objects[tid]
            return []

        # If no active tracks exist, register all new detections with new IDs
        if not self.tracked_objects:
            updated_detections = []
            for det in detections:
                det_copy = dict(det)
                det_copy["track_id"] = self.next_track_id
                self.tracked_objects[self.next_track_id] = {
                    "box": det_copy["box"],
                    "class_name": det_copy["class_name"],
                    "disappeared": 0
                }
                self.next_track_id += 1
                updated_detections.append(det_copy)
            return updated_detections

        # Match new detections against existing active tracks using IoU
        track_ids = list(self.tracked_objects.keys())
        matched_track_ids = set()
        matched_detection_indices = set()

        updated_detections = []

        # Compute IoU matrix between existing tracks and new detections
        for det_idx, det in enumerate(detections):
            best_iou = 0.0
            best_tid = None

            for tid in track_ids:
                if tid in matched_track_ids:
                    continue
                prev_track = self.tracked_objects[tid]
                
                # Match class names or calculate spatial IoU overlap
                if prev_track["class_name"] == det["class_name"]:
                    iou_val = compute_iou(prev_track["box"], det["box"])
                    if iou_val > best_iou and iou_val >= self.iou_threshold:
                        best_iou = iou_val
                        best_tid = tid

            if best_tid is not None:
                # Match found! Assign existing track ID
                det_copy = dict(det)
                det_copy["track_id"] = best_tid
                matched_track_ids.add(best_tid)
                matched_detection_indices.add(det_idx)

                # Update track state
                self.tracked_objects[best_tid] = {
                    "box": det_copy["box"],
                    "class_name": det_copy["class_name"],
                    "disappeared": 0
                }
                updated_detections.append(det_copy)

        # Register un-matched new detections as new objects
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_detection_indices:
                det_copy = dict(det)
                det_copy["track_id"] = self.next_track_id
                self.tracked_objects[self.next_track_id] = {
                    "box": det_copy["box"],
                    "class_name": det_copy["class_name"],
                    "disappeared": 0
                }
                self.next_track_id += 1
                updated_detections.append(det_copy)

        # Increment disappearance counter for un-matched existing tracks
        expired_ids = []
        for tid, track in self.tracked_objects.items():
            if tid not in matched_track_ids:
                track["disappeared"] += 1
                if track["disappeared"] > self.max_disappeared:
                    expired_ids.append(tid)
        for tid in expired_ids:
            del self.tracked_objects[tid]

        return updated_detections
