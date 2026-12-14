"""
AI Detection Engine module for AI-Waste-Segregation.
Encapsulates Ultralytics YOLO inference, model weight loading,
structured prediction parsing, and frame annotation utilities.
"""

from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path
import numpy as np

try:
    import cv2
    from ultralytics import YOLO
except ImportError:
    cv2 = None
    YOLO = None

from app.config import DEFAULT_MODEL_PATH, FALLBACK_MODEL_NAME, CONFIDENCE_THRESHOLD, WASTE_CLASSES, COCO_TO_WASTE_MAP

# Set up logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class WasteDetector:
    """
    Encapsulates YOLO model loading, image inference, detection parsing,
    and bounding box drawing for waste objects.
    """

    def __init__(self, model_path: Optional[str] = None, conf_threshold: float = CONFIDENCE_THRESHOLD) -> None:
        """
        Initialize the WasteDetector.
        Loads the YOLO model into memory once.
        """
        self.conf_threshold = conf_threshold
        self.model = None
        self.is_custom_model = False

        target_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

        if YOLO is None:
            logger.error("Ultralytics library is not installed.")
            return

        if target_path.exists():
            logger.info(f"Loading custom model weights from: {target_path}")
            try:
                self.model = YOLO(str(target_path))
                self.is_custom_model = True
                self.model_path_str = str(target_path)
            except Exception as e:
                logger.error(f"Failed to load model from {target_path}: {e}")
                self._load_fallback()
        else:
            logger.warning(f"Custom model file {target_path} not found.")
            self._load_fallback()

    def _load_fallback(self) -> None:
        """Load fallback pretrained YOLO weights (yolov8n.pt)."""
        logger.info(f"Loading fallback model: {FALLBACK_MODEL_NAME}")
        try:
            self.model = YOLO(FALLBACK_MODEL_NAME)
            self.is_custom_model = False
            self.model_path_str = FALLBACK_MODEL_NAME
        except Exception as e:
            logger.error(f"Failed to load fallback model {FALLBACK_MODEL_NAME}: {e}")
            self.model = None
            self.model_path_str = "None"

    def load_model(self, model_path: str) -> bool:
        """
        Dynamically load new YOLO model weights into memory.

        Args:
            model_path (str): Path to model weights file.

        Returns:
            bool: True if model loaded successfully, False otherwise.
        """
        p = Path(model_path)
        if not p.exists():
            logger.error(f"Model file not found: {model_path}")
            return False
        if YOLO is None:
            logger.error("Ultralytics library unavailable.")
            return False

        try:
            self.model = YOLO(str(p))
            self.is_custom_model = True
            self.model_path_str = str(p)
            logger.info(f"Successfully loaded custom model weights from: {p}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model weights from {p}: {e}")
            return False

    def get_model_info(self) -> Dict[str, Any]:
        """
        Return structured dictionary describing current loaded model.

        Returns:
            Dict[str, Any]: Model details dictionary.
        """
        classes_map = {}
        if self.model and hasattr(self.model, "names") and isinstance(self.model.names, dict):
            classes_map = {int(k): str(v) for k, v in self.model.names.items()}
        else:
            classes_map = WASTE_CLASSES

        return {
            "model_path": getattr(self, "model_path_str", "Unknown"),
            "is_custom_model": self.is_custom_model,
            "confidence_threshold": self.conf_threshold,
            "classes": classes_map,
            "num_classes": len(classes_map)
        }


    def _apply_nms(self, detections: List[Dict[str, Any]], iou_threshold: float = 0.45) -> List[Dict[str, Any]]:
        """Apply Non-Maximum Suppression and containment filtering to eliminate duplicate bounding boxes."""
        if not detections:
            return []

        sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        keep: List[Dict[str, Any]] = []

        for d in sorted_dets:
            x1, y1, x2, y2 = d["box"]
            area = max(1.0, float((x2 - x1) * (y2 - y1)))
            duplicate = False

            for k in keep:
                kx1, ky1, kx2, ky2 = k["box"]
                k_area = max(1.0, float((kx2 - kx1) * (ky2 - ky1)))

                xx1 = max(x1, kx1)
                yy1 = max(y1, ky1)
                xx2 = min(x2, kx2)
                yy2 = min(y2, ky2)

                inter_w = max(0.0, float(xx2 - xx1))
                inter_h = max(0.0, float(yy2 - yy1))
                inter_area = inter_w * inter_h

                if inter_area > 0:
                    iou = inter_area / (area + k_area - inter_area + 1e-6)
                    overlap_ratio = inter_area / min(area, k_area)

                    # Only merge if IoU is very high (>=0.45) AND 70%+ of smaller box is contained
                    if iou >= iou_threshold and overlap_ratio >= 0.70:
                        duplicate = True
                        break

            if not duplicate:
                keep.append(d)

        return keep

    def _run_single_inference(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.20,
        imgsz: int = 640
    ) -> List[Dict[str, Any]]:
        """Run single-pass YOLO inference on a frame slice."""
        if self.model is None or frame is None or frame.size == 0:
            return []

        parsed: List[Dict[str, Any]] = []
        try:
            results = self.model(frame, conf=conf_threshold, imgsz=imgsz, verbose=False)
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    coords = box.xyxy[0].cpu().numpy().tolist()
                    x1, y1, x2, y2 = [int(val) for val in coords]
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())

                    raw_label = ""
                    if self.model and hasattr(self.model, "names") and isinstance(self.model.names, dict):
                        raw_label = str(self.model.names.get(class_id, f"class_{class_id}")).lower()
                    else:
                        raw_label = str(WASTE_CLASSES.get(class_id, f"class_{class_id}")).lower()

                    class_name = COCO_TO_WASTE_MAP.get(raw_label, "plastic" if "plastic" in raw_label or "poly" in raw_label else "other_object")

                    sub_type = "Other Object"
                    if class_name == "plastic":
                        if any(kw in raw_label for kw in ["bag", "handbag", "polythene", "poly", "cover", "wrapper", "pouch", "film", "backpack", "suitcase", "sack", "packet", "tote", "grocery", "shopping", "trash", "cellophane", "tarp", "tarpaulin", "sheet", "bubble"]):
                            sub_type = "Polythene / Poly Cover"
                        elif any(kw in raw_label for kw in ["container", "cup", "bowl", "bucket", "tub", "clamshell"]):
                            sub_type = "Plastic Container"
                        elif "bottle" in raw_label:
                            sub_type = "Plastic Bottle"
                        else:
                            sub_type = "Plastic Item"

                    width = max(0, x2 - x1)
                    height = max(0, y2 - y1)
                    center_x = x1 + width // 2
                    center_y = y1 + height // 2

                    parsed.append({
                        "class_id": class_id,
                        "class_name": str(class_name).lower(),
                        "sub_type": sub_type,
                        "confidence": round(confidence, 4),
                        "box": [x1, y1, x2, y2],
                        "width": width,
                        "height": height,
                        "center": (center_x, center_y),
                        "is_low_confidence": False
                    })
        except Exception as e:
            logger.error(f"Error during single-pass YOLO inference: {e}")

        return parsed

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
        imgsz: int = 640,
        enable_dense_tiling: bool = True,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        """
        Perform YOLO inference on an input frame/image array with 2-stage multi-scale grid scanning.

        Args:
            frame (np.ndarray): Image array (BGR format as read by OpenCV).
            conf_threshold (Optional[float]): Overriding confidence threshold.
            imgsz (int): Inference image resolution (default 640).

        Returns:
            List[Dict[str, Any]]: List of structured detection dictionaries.
        """
        if self.model is None:
            logger.error("YOLO model is not initialized.")
            return []

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            logger.warning("Invalid or empty frame provided for detection.")
            return []

        # Internal adaptive confidence threshold (default 0.20 for maximum plastic item sensitivity)
        active_conf = conf_threshold if conf_threshold is not None else 0.20

        # 1. Full-frame pass
        parsed_detections = self._run_single_inference(frame, conf_threshold=active_conf, imgsz=imgsz)

        # 2. Multi-tile quadrant scan for high-resolution & dense waste images
        h, w, _ = frame.shape
        if h >= 300 and w >= 300:
            half_h, half_w = h // 2, w // 2
            overlap_h, overlap_w = int(h * 0.12), int(w * 0.12)

            tiles = [
                (0, 0, min(w, half_w + overlap_w), min(h, half_h + overlap_h)),
                (max(0, half_w - overlap_w), 0, w, min(h, half_h + overlap_h)),
                (0, max(0, half_h - overlap_h), min(w, half_w + overlap_w), h),
                (max(0, half_w - overlap_w), max(0, half_h - overlap_h), w, h),
            ]

            for tx1, ty1, tx2, ty2 in tiles:
                tile_crop = frame[ty1:ty2, tx1:tx2]
                tile_dets = self._run_single_inference(tile_crop, conf_threshold=active_conf, imgsz=imgsz)
                for td in tile_dets:
                    bx1, by1, bx2, by2 = td["box"]
                    td["box"] = [bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1]
                    td["width"] = td["box"][2] - td["box"][0]
                    td["height"] = td["box"][3] - td["box"][1]
                    td["center"] = (td["box"][0] + td["width"] // 2, td["box"][1] + td["height"] // 2)
                    parsed_detections.append(td)

        # 3. Smart NMS Fusion
        return self._apply_nms(parsed_detections, iou_threshold=0.45)

    def annotate_frame(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw clean, color-coded bounding boxes highlighting Polythene Covers, Plastic Containers, and Plastic Objects.

        Args:
            frame (np.ndarray): Original image frame.
            detections (List[Dict[str, Any]]): List of detections from detect().

        Returns:
            np.ndarray: Annotated frame copy.
        """
        if frame is None or not isinstance(frame, np.ndarray):
            return frame

        annotated = frame.copy()
        if cv2 is None:
            return annotated

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            cname = det["class_name"].lower()
            sub_type = det.get("sub_type", "Plastic" if cname == "plastic" else "Other Object")
            conf = det["confidence"]
            track_id = det.get("track_id")

            # Distinct Color: Cyan/Blue for Plastic & Polythene, Vibrant Green for Other Object
            if cname == "plastic":
                color = (255, 144, 30)  # Cyan/Blue BGR
                display_title = sub_type
            else:
                color = (83, 200, 0)   # Bright Green BGR
                display_title = "Other Object"

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

            # Label banner text
            if track_id is not None:
                text = f"{display_title} #{track_id} ({conf * 100:.0f}%)"
            else:
                text = f"{display_title} ({conf * 100:.0f}%)"

            # Put label banner
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - text_h - 10)), (x1 + text_w + 10, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 5, max(text_h + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        return annotated


    def detect_image_file(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        conf_threshold: Optional[float] = None
    ) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
        """
        Load an image file from disk, run detection, annotate bounding boxes,
        optionally save the annotated image to disk, and return results.

        Args:
            image_path (str): Absolute or relative path to input image file.
            output_path (Optional[str]): Path to save annotated output image.
            conf_threshold (Optional[float]): Overriding confidence threshold.

        Returns:
            Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
                (annotated_frame, list_of_detections) or (None, []) on error.
        """
        img_path = Path(image_path)
        if not img_path.exists():
            logger.error(f"Input image file not found: {image_path}")
            return None, []

        if cv2 is None:
            logger.error("OpenCV is not available.")
            return None, []

        frame = cv2.imread(str(img_path))
        if frame is None:
            logger.error(f"Failed to decode image file: {image_path}")
            return None, []

        # Perform detection
        detections = self.detect(frame, conf_threshold=conf_threshold)

        # Draw annotations
        annotated = self.annotate_frame(frame, detections)

        # Save annotated image if requested
        if output_path and annotated is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), annotated)
            logger.info(f"Annotated image saved to: {out_p}")

        return annotated, detections

