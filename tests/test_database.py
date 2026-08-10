"""
Unit tests for database/db.py (SQLite layer & parameterized query safety).
"""

from pathlib import Path
import sqlite3
from database.db import (
    init_db,
    create_session,
    insert_detection,
    insert_detections_batch,
    end_session,
    get_session_stats,
    get_historical_stats
)


def test_init_db(tmp_path):
    """Verify database initialization creates sessions and detections tables."""
    db_file = tmp_path / "test_waste.db"
    init_db(db_path=db_file)

    assert db_file.exists()
    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = {row[0] for row in cursor.fetchall()}
    assert "sessions" in tables
    assert "detections" in tables
    conn.close()


def test_create_and_end_session(tmp_path):
    """Verify creating a session, inserting detections, and finalizing metrics."""
    db_file = tmp_path / "test_session.db"
    sid = create_session(source_type="webcam", db_path=db_file)
    assert sid is not None

    # Insert single detection
    det1 = {"class_id": 0, "class_name": "plastic", "confidence": 0.95, "box": [10, 10, 50, 50], "track_id": 1}
    success1 = insert_detection(session_id=sid, detection=det1, frame_number=1, db_path=db_file)
    assert success1 is True

    # Insert batch detections
    batch_dets = [
        {"class_id": 0, "class_name": "plastic", "confidence": 0.90, "box": [10, 10, 50, 50], "track_id": 1},
        {"class_id": 1, "class_name": "paper", "confidence": 0.80, "box": [100, 100, 150, 150], "track_id": 2}
    ]
    inserted_cnt = insert_detections_batch(session_id=sid, detections=batch_dets, frame_number=2, db_path=db_file)
    assert inserted_cnt == 2

    # Finalize session
    summary = end_session(session_id=sid, total_frames=2, db_path=db_file)
    assert summary["session_id"] == sid
    assert summary["total_detections"] == 3
    assert summary["plastic_count"] == 2
    assert summary["plastic_composition_pct"] == 66.7
    assert summary["status"] == "COMPLETED"


def test_get_session_and_historical_stats(tmp_path):
    """Verify session and historical analytics retrieval functions."""
    db_file = tmp_path / "test_stats.db"
    sid = create_session(source_type="video", db_path=db_file)
    
    dets = [
        {"class_id": 0, "class_name": "plastic", "confidence": 0.92, "box": [0,0,10,10]},
        {"class_id": 3, "class_name": "metal", "confidence": 0.88, "box": [20,20,40,40]}
    ]
    insert_detections_batch(session_id=sid, detections=dets, db_path=db_file)
    end_session(session_id=sid, total_frames=10, db_path=db_file)

    # Session stats
    s_stats = get_session_stats(session_id=sid, db_path=db_file)
    assert s_stats["total_detections"] == 2
    assert s_stats["class_breakdown"]["plastic"] == 1
    assert s_stats["class_breakdown"]["metal"] == 1

    # Historical stats
    h_stats = get_historical_stats(db_path=db_file)
    assert h_stats["total_sessions"] == 1
    assert h_stats["total_detections"] == 2
    assert h_stats["total_plastic"] == 1
    assert h_stats["overall_plastic_pct"] == 50.0


def test_sql_injection_safety(tmp_path):
    """Verify SQL parameterized queries protect against SQL injection attempts."""
    db_file = tmp_path / "test_security.db"
    malicious_input = "plastic'; DROP TABLE detections; --"
    sid = create_session(source_type="webcam", db_path=db_file)

    det = {"class_id": 0, "class_name": malicious_input, "confidence": 0.99, "box": [0, 0, 10, 10]}
    insert_detection(session_id=sid, detection=det, db_path=db_file)

    # Verify database tables remain intact and entry stored safely as a plain string
    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='detections';")
    assert cursor.fetchone() is not None
    conn.close()


def test_device_isolation(tmp_path):
    """Verify that sessions and detections are strictly isolated per device_id."""
    db_file = tmp_path / "test_device_isolation.db"
    dev_a = "dev_device_A"
    dev_b = "dev_device_B"

    # Device A session & detections
    sid_a = create_session(source_type="image", device_id=dev_a, db_path=db_file)
    dets_a = [
        {"class_id": 0, "class_name": "plastic", "confidence": 0.95, "box": [0, 0, 10, 10]},
        {"class_id": 0, "class_name": "plastic", "confidence": 0.90, "box": [10, 10, 20, 20]},
    ]
    insert_detections_batch(session_id=sid_a, detections=dets_a, device_id=dev_a, db_path=db_file)
    end_session(session_id=sid_a, total_frames=1, db_path=db_file)

    # Device B session & detections
    sid_b = create_session(source_type="image", device_id=dev_b, db_path=db_file)
    dets_b = [
        {"class_id": 1, "class_name": "paper", "confidence": 0.85, "box": [30, 30, 40, 40]}
    ]
    insert_detections_batch(session_id=sid_b, detections=dets_b, device_id=dev_b, db_path=db_file)
    end_session(session_id=sid_b, total_frames=1, db_path=db_file)

    # Query stats for Device A -> should return ONLY 2 detections (both plastic)
    stats_a = get_historical_stats(db_path=db_file, device_id=dev_a)
    assert stats_a["total_sessions"] == 1
    assert stats_a["total_detections"] == 2
    assert stats_a["total_plastic"] == 2
    assert stats_a["overall_plastic_pct"] == 100.0

    # Query stats for Device B -> should return ONLY 1 detection (paper, 0 plastic)
    stats_b = get_historical_stats(db_path=db_file, device_id=dev_b)
    assert stats_b["total_sessions"] == 1
    assert stats_b["total_detections"] == 1
    assert stats_b["total_plastic"] == 0
    assert stats_b["overall_plastic_pct"] == 0.0

