"""
Unit tests for dataset validation module (dataset/validate_dataset.py).
"""

from pathlib import Path
import numpy as np
import cv2
from dataset.validate_dataset import validate_yolo_dataset


def test_validate_yolo_dataset_structure(tmp_path):
    """Verify validate_yolo_dataset creates required directories and runs checks."""
    # Create empty dataset folder with data.yaml
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    
    yaml_content = "train: train/images\nval: val/images\nnames:\n  0: plastic\n  1: paper\n"
    with open(ds_dir / "data.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)

    is_valid, report = validate_yolo_dataset(dataset_dir=ds_dir)
    assert is_valid is True
    assert report["train_images"] == 0
    assert report["val_images"] == 0
    assert (ds_dir / "train" / "images").exists()


def test_validate_yolo_dataset_malformed_annotation(tmp_path):
    """Verify dataset validator catches malformed annotation line formats and invalid class IDs."""
    ds_dir = tmp_path / "bad_dataset"
    img_dir = ds_dir / "train" / "images"
    lbl_dir = ds_dir / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    with open(ds_dir / "data.yaml", "w", encoding="utf-8") as f:
        f.write("train: train/images\n")

    # Create dummy image and malformed label file
    cv2.imwrite(str(img_dir / "sample.jpg"), np.zeros((10, 10, 3), dtype=np.uint8))
    
    # Class ID 99 is invalid, bounding box > 1.0 is invalid
    with open(lbl_dir / "sample.txt", "w", encoding="utf-8") as f:
        f.write("99 0.5 0.5 1.5 0.2\n")

    is_valid, report = validate_yolo_dataset(dataset_dir=ds_dir)
    assert is_valid is False
    assert report["status"] == "FAIL"
    assert len(report["errors"]) > 0


def test_validate_yolo_dataset_valid_sample(tmp_path):
    """Verify dataset validator passes clean YOLO annotations."""
    ds_dir = tmp_path / "clean_dataset"
    img_dir = ds_dir / "train" / "images"
    lbl_dir = ds_dir / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    with open(ds_dir / "data.yaml", "w", encoding="utf-8") as f:
        f.write("train: train/images\n")

    cv2.imwrite(str(img_dir / "item1.jpg"), np.zeros((10, 10, 3), dtype=np.uint8))
    
    # Valid plastic (0) annotation: class_id x_center y_center width height
    with open(lbl_dir / "item1.txt", "w", encoding="utf-8") as f:
        f.write("0 0.5 0.5 0.2 0.3\n")

    is_valid, report = validate_yolo_dataset(dataset_dir=ds_dir)
    assert is_valid is True
    assert report["status"] == "PASS"
    assert report["class_distribution"][0] == 1
