"""
Video stream and file processing pipeline for AI-Waste-Segregation.
Handles frame-by-frame capture, YOLO detection, real-time FPS rendering,
GUI display windows with 'Q' key interrupt, and processed video export.
"""

import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Callable
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from detection.detector import WasteDetector
from app.config import CONFIDENCE_THRESHOLD, OUTPUT_DIR

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def check_camera_availability(camera_index: int = 0) -> bool:
    """
    Check if a webcam camera device is available and accessible.

    Args:
        camera_index (int): Camera hardware index (default 0).

    Returns:
        bool: True if camera can be opened, False otherwise.
    """
    if cv2 is None:
        return False
    try:
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            return ret and frame is not None
        return False
    except Exception:
        return False


class VideoProcessor:
    """
    Encapsulates video stream reading, frame-by-frame YOLO inference,
    FPS measurement, keyboard interrupts, and optional video file writing.
    """

    def __init__(self, detector: Optional[WasteDetector] = None, enable_tracking: bool = True) -> None:
        """
        Initialize VideoProcessor with a WasteDetector and WasteTracker instance.
        """
        from detection.tracker import WasteTracker
        self.detector = detector if detector is not None else WasteDetector()
        self.enable_tracking = enable_tracking
        self.tracker = WasteTracker() if enable_tracking else None

    def process_video(
        self,
        source: str,
        output_path: Optional[str] = None,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        imgsz: int = 640,
        show_window: bool = False,
        frame_callback: Optional[Callable[[np.ndarray, list, float], None]] = None
    ) -> Dict[str, Any]:

        """
        Process a video file or camera stream sequentially.

        Args:
            source (str): Video file path or camera index (e.g., "0" or "webcam").
            output_path (Optional[str]): Destination path for annotated MP4/AVI file.
            conf_threshold (float): Confidence threshold for detections.
            imgsz (int): Inference image size.
            show_window (bool): Whether to display OpenCV GUI window (press 'q' to exit).
            frame_callback (Optional[Callable]): Optional callback per processed frame.

        Returns:
            Dict[str, Any]: Summary dictionary containing frame counts, runtime, and average FPS.
        """
        if cv2 is None:
            logger.error("OpenCV library is not available.")
            return {"status": "error", "message": "OpenCV not installed"}

        if self.tracker:
            self.tracker.reset()

        is_webcam = source in ("webcam", "0") or (isinstance(source, str) and source.isdigit())
        cap_source: Any = int(source) if (isinstance(source, str) and source.isdigit()) else (0 if source == "webcam" else source)

        if is_webcam:
            cap = cv2.VideoCapture(cap_source, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY)
        else:
            cap = cv2.VideoCapture(cap_source)

        if not cap.isOpened():
            err_msg = (
                f"Failed to open video source: {source}.\n"
                f"If using a webcam: ensure your camera is connected, driver is active, and no other app (e.g. Zoom/Teams/Browser) is using it."
            )
            logger.error(err_msg)
            return {"status": "error", "message": err_msg}


        # Video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Setup VideoWriter if output requested
        writer = None
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') # type: ignore
            writer = cv2.VideoWriter(str(out_p), fourcc, source_fps, (frame_width, frame_height))
            logger.info(f"Exporting processed video to: {out_p}")

        processed_frames = 0
        total_detections_count = 0
        start_time = time.time()

        logger.info(f"Starting video processing for source: {source}")

        try:
            while cap.isOpened():
                frame_start = time.time()
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                processed_frames += 1

                # Perform raw detection with resolution setting
                raw_detections = self.detector.detect(frame, conf_threshold=conf_threshold, imgsz=imgsz)

                # Attach tracking IDs if tracker active
                if self.tracker:
                    detections = self.tracker.update(raw_detections)
                else:
                    detections = raw_detections

                total_detections_count += len(detections)

                # Draw annotations
                annotated = self.detector.annotate_frame(frame, detections)

                # Compute FPS
                elapsed_frame = time.time() - frame_start
                current_fps = 1.0 / elapsed_frame if elapsed_frame > 0 else 0.0

                # Draw FPS overlay
                fps_text = f"FPS: {current_fps:.1f} | Frame: {processed_frames}"
                cv2.putText(annotated, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

                # Save frame to output file if writer active
                if writer is not None:
                    writer.write(annotated)

                # Invoke callback if provided
                if frame_callback:
                    frame_callback(annotated, detections, current_fps)

                # GUI Window display and 'Q' interrupt handling
                if show_window:
                    cv2.imshow("AI Waste Segregation - Stream View", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("User requested exit via 'Q' key.")
                        break

        except Exception as e:
            logger.error(f"Error during video processing loop: {e}")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show_window and cv2 is not None:
                cv2.destroyAllWindows()

        total_runtime = time.time() - start_time
        avg_fps = processed_frames / total_runtime if total_runtime > 0 else 0.0

        summary = {
            "status": "success",
            "source": source,
            "total_frames_in_file": total_frames,
            "processed_frames": processed_frames,
            "total_detections": total_detections_count,
            "runtime_seconds": round(total_runtime, 2),
            "average_fps": round(avg_fps, 2),
            "output_path": output_path
        }
        logger.info(f"Video processing finished. Processed {processed_frames} frames in {total_runtime:.2f}s (Avg FPS: {avg_fps:.1f})")
        return summary
