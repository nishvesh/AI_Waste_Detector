"""
SQLite Database Layer for AI-Waste-Segregation.
Manages relational database tables (sessions, detections), handles parameterized
SQL insertions, logs tracking IDs, and computes session and historical waste_analytics.
"""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging

from app.config import DB_PATH, WASTE_CLASSES

logger = logging.getLogger(__name__)


def get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """
    Establish and return a SQLite database connection with dictionary row formatting.

    Args:
        db_path (Path): Path to SQLite database file.

    Returns:
        sqlite3.Connection: Database connection instance.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def migrate_db_schema(db_path: Path = DB_PATH) -> None:
    """
    Ensure existing database tables are migrated safely by adding device_id column if missing.
    """
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        
        # Check sessions table columns
        cursor.execute("PRAGMA table_info(sessions);")
        sess_cols = [row["name"] for row in cursor.fetchall()]
        if sess_cols and "device_id" not in sess_cols:
            cursor.execute("ALTER TABLE sessions ADD COLUMN device_id TEXT NOT NULL DEFAULT 'default_device';")
            logger.info("Migrated 'sessions' table: added 'device_id' column.")

        # Check detections table columns
        cursor.execute("PRAGMA table_info(detections);")
        det_cols = [row["name"] for row in cursor.fetchall()]
        if det_cols and "device_id" not in det_cols:
            cursor.execute("ALTER TABLE detections ADD COLUMN device_id TEXT NOT NULL DEFAULT 'default_device';")
            logger.info("Migrated 'detections' table: added 'device_id' column.")

        conn.commit()


def init_db(db_path: Path = DB_PATH) -> None:
    """
    Initialize SQLite database tables (sessions, detections) using safe DDL statements and migrate schema.

    Args:
        db_path (Path): Target database file path.
    """
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        # Create sessions summary table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                device_id TEXT NOT NULL DEFAULT 'default_device',
                source_type TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                total_frames INTEGER DEFAULT 0,
                total_detections INTEGER DEFAULT 0,
                plastic_count INTEGER DEFAULT 0,
                plastic_composition_pct REAL DEFAULT 0.0,
                status TEXT DEFAULT 'ACTIVE'
            );
        """)

        # Create detailed detections log table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                device_id TEXT NOT NULL DEFAULT 'default_device',
                timestamp TEXT NOT NULL,
                frame_number INTEGER DEFAULT 0,
                class_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                track_id INTEGER,
                box_x1 INTEGER,
                box_y1 INTEGER,
                box_x2 INTEGER,
                box_y2 INTEGER,
                is_low_confidence INTEGER DEFAULT 0,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            );
        """)
        conn.commit()

    migrate_db_schema(db_path)
    logger.info(f"Database initialized and schema verified at: {db_path}")


def create_session(
    source_type: str = "webcam",
    session_id: Optional[str] = None,
    device_id: str = "default_device",
    db_path: Path = DB_PATH
) -> str:
    """
    Create a new detection session record tagged with a specific device_id.

    Args:
        source_type (str): Source medium ('webcam', 'video', 'image').
        session_id (Optional[str]): Optional custom session UUID.
        device_id (str): Unique client device token.
        db_path (Path): Target database file path.

    Returns:
        str: Generated session ID string.
    """
    init_db(db_path)
    sid = session_id if session_id else f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:6]}"
    start_iso = datetime.now().isoformat()

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO sessions (session_id, device_id, source_type, start_time, status) VALUES (?, ?, ?, ?, 'ACTIVE')",
            (sid, device_id, source_type, start_iso)
        )
        conn.commit()

    logger.info(f"Created session '{sid}' for device '{device_id}' (source: {source_type})")
    return sid


def insert_detection(
    session_id: str,
    detection: Dict[str, Any],
    frame_number: int = 0,
    device_id: str = "default_device",
    db_path: Path = DB_PATH
) -> bool:
    """
    Insert a single detection record into database tagged with device_id.

    Args:
        session_id (str): Associated session ID.
        detection (Dict[str, Any]): Detection details dictionary.
        frame_number (int): Video frame index.
        device_id (str): Unique client device token.
        db_path (Path): Target database file path.

    Returns:
        bool: True if inserted successfully.
    """
    box = detection.get("box", [0, 0, 0, 0])
    ts = datetime.now().isoformat()

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO detections (
                session_id, device_id, timestamp, frame_number, class_id, class_name,
                confidence, track_id, box_x1, box_y1, box_x2, box_y2, is_low_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                device_id,
                ts,
                frame_number,
                detection.get("class_id", 0),
                str(detection.get("class_name", "unknown")).lower(),
                float(detection.get("confidence", 0.0)),
                detection.get("track_id"),
                box[0] if len(box) >= 4 else 0,
                box[1] if len(box) >= 4 else 0,
                box[2] if len(box) >= 4 else 0,
                box[3] if len(box) >= 4 else 0,
                1 if detection.get("is_low_confidence") else 0
            )
        )
        conn.commit()
    return True


def insert_detections_batch(
    session_id: str,
    detections: List[Dict[str, Any]],
    frame_number: int = 0,
    device_id: str = "default_device",
    db_path: Path = DB_PATH
) -> int:
    """
    Insert multiple detection records in a single batch transaction tagged with device_id.

    Args:
        session_id (str): Associated session ID.
        detections (List[Dict[str, Any]]): List of detection dictionaries.
        frame_number (int): Video frame index.
        device_id (str): Unique client device token.
        db_path (Path): Target database file path.

    Returns:
        int: Count of inserted records.
    """
    if not detections:
        return 0

    ts = datetime.now().isoformat()
    records = []
    for det in detections:
        box = det.get("box", [0, 0, 0, 0])
        records.append((
            session_id,
            device_id,
            ts,
            frame_number,
            det.get("class_id", 0),
            str(det.get("class_name", "unknown")).lower(),
            float(det.get("confidence", 0.0)),
            det.get("track_id"),
            box[0] if len(box) >= 4 else 0,
            box[1] if len(box) >= 4 else 0,
            box[2] if len(box) >= 4 else 0,
            box[3] if len(box) >= 4 else 0,
            1 if det.get("is_low_confidence") else 0
        ))

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany(
            """
            INSERT INTO detections (
                session_id, device_id, timestamp, frame_number, class_id, class_name,
                confidence, track_id, box_x1, box_y1, box_x2, box_y2, is_low_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records
        )
        conn.commit()

    return len(records)


def end_session(session_id: str, total_frames: int = 0, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Finalize session, calculate detection totals and plastic composition, and update session record.

    Args:
        session_id (str): Target session ID.
        total_frames (int): Total frames processed.
        db_path (Path): Target database file path.

    Returns:
        Dict[str, Any]: Final session summary dictionary.
    """
    end_iso = datetime.now().isoformat()

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        # Count distinct detections or unique tracking IDs
        cursor.execute(
            "SELECT COUNT(*) as total, SUM(CASE WHEN class_name='plastic' THEN 1 ELSE 0 END) as plastic FROM detections WHERE session_id=?",
            (session_id,)
        )
        row = cursor.fetchone()
        tot_det = row["total"] if row and row["total"] else 0
        plastic_det = row["plastic"] if row and row["plastic"] else 0

        pct = round((plastic_det / float(tot_det) * 100.0), 1) if tot_det > 0 else 0.0

        # Update session status
        cursor.execute(
            """
            UPDATE sessions
            SET end_time=?, total_frames=?, total_detections=?, plastic_count=?, plastic_composition_pct=?, status='COMPLETED'
            WHERE session_id=?
            """,
            (end_iso, total_frames, tot_det, plastic_det, pct, session_id)
        )
        conn.commit()

    logger.info(f"Session '{session_id}' ended. Detections: {tot_det}, Plastic: {plastic_det} ({pct}%)")
    return {
        "session_id": session_id,
        "total_frames": total_frames,
        "total_detections": tot_det,
        "plastic_count": plastic_det,
        "plastic_composition_pct": pct,
        "status": "COMPLETED"
    }


def get_session_stats(session_id: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Retrieve statistics and class breakdowns for a specific session.

    Args:
        session_id (str): Session ID.
        db_path (Path): Database file path.

    Returns:
        Dict[str, Any]: Detailed session stats dictionary.
    """
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,))
        sess_row = cursor.fetchone()
        if not sess_row:
            return {"status": "not_found", "session_id": session_id}

        cursor.execute(
            "SELECT class_name, COUNT(*) as cnt FROM detections WHERE session_id=? GROUP BY class_name",
            (session_id,)
        )
        class_rows = cursor.fetchall()
        class_breakdown = {row["class_name"]: row["cnt"] for row in class_rows}

        return {
            "session_id": sess_row["session_id"],
            "source_type": sess_row["source_type"],
            "start_time": sess_row["start_time"],
            "end_time": sess_row["end_time"],
            "total_frames": sess_row["total_frames"],
            "total_detections": sess_row["total_detections"],
            "plastic_count": sess_row["plastic_count"],
            "plastic_composition_pct": sess_row["plastic_composition_pct"],
            "class_breakdown": class_breakdown,
            "status": sess_row["status"]
        }


def get_historical_stats(db_path: Path = DB_PATH, device_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Retrieve detection history and aggregate metrics, optionally filtered by device_id.

    Args:
        db_path (Path): Database file path.
        device_id (Optional[str]): If provided, filters stats strictly for this device_id.

    Returns:
        Dict[str, Any]: Historical analytics dictionary.
    """
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        if device_id:
            cursor.execute("SELECT COUNT(*) as total_sessions FROM sessions WHERE status='COMPLETED' AND device_id=?", (device_id,))
            s_row = cursor.fetchone()
            tot_sessions = s_row["total_sessions"] if s_row else 0

            cursor.execute(
                "SELECT COUNT(*) as total_detections, SUM(CASE WHEN class_name='plastic' THEN 1 ELSE 0 END) as total_plastic FROM detections WHERE device_id=?",
                (device_id,)
            )
            d_row = cursor.fetchone()
            tot_detections = d_row["total_detections"] if d_row and d_row["total_detections"] else 0
            tot_plastic = d_row["total_plastic"] if d_row and d_row["total_plastic"] else 0

            cursor.execute(
                "SELECT class_name, COUNT(*) as cnt FROM detections WHERE device_id=? GROUP BY class_name ORDER BY cnt DESC",
                (device_id,)
            )
            c_rows = cursor.fetchall()
            historical_class_counts = {row["class_name"]: row["cnt"] for row in c_rows}

            cursor.execute(
                "SELECT session_id, source_type, start_time, total_detections, plastic_count, plastic_composition_pct FROM sessions WHERE device_id=? ORDER BY start_time DESC LIMIT 50",
                (device_id,)
            )
            recent_sessions = [dict(r) for r in cursor.fetchall()]
        else:
            cursor.execute("SELECT COUNT(*) as total_sessions FROM sessions WHERE status='COMPLETED'")
            s_row = cursor.fetchone()
            tot_sessions = s_row["total_sessions"] if s_row else 0

            cursor.execute("SELECT COUNT(*) as total_detections, SUM(CASE WHEN class_name='plastic' THEN 1 ELSE 0 END) as total_plastic FROM detections")
            d_row = cursor.fetchone()
            tot_detections = d_row["total_detections"] if d_row and d_row["total_detections"] else 0
            tot_plastic = d_row["total_plastic"] if d_row and d_row["total_plastic"] else 0

            cursor.execute("SELECT class_name, COUNT(*) as cnt FROM detections GROUP BY class_name ORDER BY cnt DESC")
            c_rows = cursor.fetchall()
            historical_class_counts = {row["class_name"]: row["cnt"] for row in c_rows}

            cursor.execute("SELECT session_id, source_type, start_time, total_detections, plastic_count, plastic_composition_pct FROM sessions ORDER BY start_time DESC LIMIT 50")
            recent_sessions = [dict(r) for r in cursor.fetchall()]

        overall_pct = round((tot_plastic / float(tot_detections) * 100.0), 1) if tot_detections > 0 else 0.0

        return {
            "total_sessions": tot_sessions,
            "total_detections": tot_detections,
            "total_plastic": tot_plastic,
            "overall_plastic_pct": overall_pct,
            "class_distribution": historical_class_counts,
            "recent_sessions": recent_sessions
        }


def clear_history(db_path: Path = DB_PATH, device_id: Optional[str] = None) -> bool:
    """
    Clear historical detection records, optionally filtered by device_id.

    Args:
        db_path (Path): Path to SQLite database.
        device_id (Optional[str]): If provided, clears only records for this device.

    Returns:
        bool: True if cleared successfully.
    """
    init_db(db_path)
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            if device_id:
                cursor.execute("DELETE FROM detections WHERE device_id=?;", (device_id,))
                cursor.execute("DELETE FROM sessions WHERE device_id=?;", (device_id,))
            else:
                cursor.execute("DELETE FROM detections;")
                cursor.execute("DELETE FROM sessions;")
                cursor.execute("DELETE FROM sqlite_sequence WHERE name IN ('detections', 'sessions');")
            conn.commit()
            cursor.execute("VACUUM;")
            conn.commit()
        logger.info(f"Database history cleared successfully for device '{device_id if device_id else 'ALL'}'")
        return True
    except Exception as e:
        logger.error(f"Failed to clear database history: {e}")
        return False


