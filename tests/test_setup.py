"""
Phase 1 Skeleton & Setup Verification Unit Tests.
"""

from pathlib import Path
from app.config import BASE_DIR, CONFIDENCE_THRESHOLD, WASTE_CLASSES, PLASTIC_ALERT_THRESHOLD

def test_base_dir_exists():
    """Verify that the base directory path is valid and exists."""
    assert BASE_DIR.exists()
    assert BASE_DIR.is_dir()

def test_config_values():
    """Verify central configuration default thresholds and mappings."""
    assert CONFIDENCE_THRESHOLD == 0.25
    assert PLASTIC_ALERT_THRESHOLD == 60.0
    assert len(WASTE_CLASSES) == 2
    assert WASTE_CLASSES[0] == "plastic"
    assert WASTE_CLASSES[1] == "other_object"

def test_project_structure_directories():
    """Verify required subdirectories exist."""
    required_dirs = [
        "app", "detection", "waste_analytics", "segregation",
        "database", "training", "dataset", "models",
        "dashboard", "tests"
    ]
    for folder in required_dirs:
        dir_path = BASE_DIR / folder
        assert dir_path.exists(), f"Directory {folder} does not exist"
        assert dir_path.is_dir(), f"{folder} is not a directory"
