"""
End-to-End Integration Test Suite for AI-Waste-Segregation.
Tests complete pipeline integration for:
1. Image File -> Detector -> Counter -> Plastic Composition -> Recommender -> Database.
2. Video File -> VideoProcessor -> WasteTracker -> Session Counter -> Database.
"""

from pathlib import Path
import numpy as np
import cv2

from detection.detector import WasteDetector
from detection.video_processor import VideoProcessor
from waste_analytics.counter import ObjectCounter
from waste_analytics.composition import calculate_plastic_composition
from segregation.recommender import SegregationRecommender
from waste_analytics.alerts import check_plastic_alert
from database.db import (
    init_db, create_session, insert_detections_batch, end_session, get_session_stats
)


def test_image_end_to_end_pipeline(tmp_path):
    """
    Test End-to-End Image Pipeline:
    Image File -> WasteDetector -> ObjectCounter -> Composition -> Recommender -> Database.
    """
    db_file = tmp_path / "integration_img.db"
    init_db(db_path=db_file)

    detector = WasteDetector()
    recommender = SegregationRecommender()

    # 1. Input Image
    img_path = tmp_path / "test_waste.jpg"
    out_path = tmp_path / "annotated_waste.jpg"
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(dummy_img, (100, 100), (200, 200), (0, 255, 0), -1)
    cv2.imwrite(str(img_path), dummy_img)

    # 2. Detector
    annotated, detections = detector.detect_image_file(str(img_path), output_path=str(out_path))
    assert annotated is not None
    assert isinstance(detections, list)

    # Inject simulated detections to verify full analytics flow
    sim_dets = [
        {"class_id": 0, "class_name": "plastic", "confidence": 0.94, "box": [10, 10, 50, 50]},
        {"class_id": 1, "class_name": "paper", "confidence": 0.82, "box": [100, 100, 150, 150]}
    ]

    # 3. Analytics Counter & Composition
    counter = ObjectCounter()
    counts = counter.count_frame(sim_dets)
    assert counts["plastic_count"] == 1
    assert counts["total_count"] == 2

    comp = calculate_plastic_composition(counts["plastic_count"], counts["total_count"])
    assert comp["composition_percentage"] == 50.0

    # 4. Alert & Segregation Recommendations
    alert = check_plastic_alert(comp["composition_percentage"], threshold=60.0)
    assert alert["alert_triggered"] is False

    recs = recommender.recommend(sim_dets)
    assert len(recs) == 2
    bin_names = {r["bin_name"] for r in recs}
    assert "Blue Plastic Bin" in bin_names
    assert "Green General Waste Bin" in bin_names

    # 5. Database Logging
    sid = create_session(source_type="image", db_path=db_file)
    insert_detections_batch(sid, sim_dets, frame_number=1, db_path=db_file)
    end_res = end_session(sid, total_frames=1, db_path=db_file)

    assert end_res["total_detections"] == 2
    assert end_res["plastic_count"] == 1
    assert end_res["plastic_composition_pct"] == 50.0

    stats = get_session_stats(sid, db_path=db_file)
    assert stats["class_breakdown"]["plastic"] == 1
    assert stats["class_breakdown"]["paper"] == 1


def test_video_end_to_end_pipeline(tmp_path):
    """
    Test End-to-End Video Pipeline:
    Synthetic MP4 -> VideoProcessor -> WasteTracker -> ObjectCounter -> Database.
    """
    db_file = tmp_path / "integration_vid.db"
    init_db(db_path=db_file)

    detector = WasteDetector()
    processor = VideoProcessor(detector=detector, enable_tracking=True)

    # 1. Create 10-frame synthetic MP4 video
    vid_path = tmp_path / "stream_waste.mp4"
    out_vid = tmp_path / "annotated_stream.mp4"
    w, h = 320, 240
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (w, h)) # type: ignore

    for i in range(10):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 2, 10), (50 + i * 2, 50), (255, 0, 0), -1)
        writer.write(frame)
    writer.release()

    # 2. Process Video Pipeline
    sid = create_session(source_type="video", db_path=db_file)
    summary = processor.process_video(
        source=str(vid_path),
        output_path=str(out_vid),
        conf_threshold=0.50,
        show_window=False
    )

    assert summary["status"] == "success"
    assert summary["processed_frames"] == 10

    # 3. Finalize Video Session
    end_res = end_session(sid, total_frames=10, db_path=db_file)
    assert end_res["status"] == "COMPLETED"
    assert end_res["total_frames"] == 10
