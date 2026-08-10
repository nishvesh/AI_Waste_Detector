"""
Unit tests for detection/video_processor.py (VideoProcessor module).
"""

import cv2
import numpy as np
from detection.detector import WasteDetector
from detection.video_processor import VideoProcessor


def test_video_processor_invalid_source():
    """Verify VideoProcessor returns an error dict when given a non-existent file."""
    processor = VideoProcessor()
    res = processor.process_video(source="non_existent_video_path.mp4")
    assert res["status"] == "error"
    assert "message" in res


def test_video_processor_synthetic_video(tmp_path):
    """Verify processing of a valid synthetic video file."""
    detector = WasteDetector()
    processor = VideoProcessor(detector=detector)

    test_vid_path = tmp_path / "synthetic_waste.mp4"
    out_vid_path = tmp_path / "annotated_synthetic_waste.mp4"

    # Create a 15-frame synthetic MP4 file
    width, height = 320, 240
    fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # type: ignore
    writer = cv2.VideoWriter(str(test_vid_path), fourcc, fps, (width, height))

    for i in range(15):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Draw a moving square
        cv2.rectangle(frame, (20 + i * 5, 20), (80 + i * 5, 80), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()

    # Process synthetic video file
    summary = processor.process_video(
        source=str(test_vid_path),
        output_path=str(out_vid_path),
        conf_threshold=0.50,
        show_window=False
    )

    assert summary["status"] == "success"
    assert summary["processed_frames"] == 15
    assert summary["average_fps"] >= 0.0
    assert out_vid_path.exists()


def test_check_camera_availability():
    """Verify check_camera_availability returns a boolean safely without crashing."""
    from detection.video_processor import check_camera_availability
    result = check_camera_availability(camera_index=999) # Non-existent camera index
    assert isinstance(result, bool)
    assert result is False

