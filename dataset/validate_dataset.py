"""
Dataset Integrity & Validation Script for AI-Waste-Segregation.
Validates YOLO dataset structure, data.yaml configuration, image-label pairing,
YOLO label syntax (<class_id> <x> <y> <w> <h>), bounding box coordinate bounds (0.0 - 1.0),
and class distribution stats.
"""

from typing import Dict, Any, List, Tuple
from pathlib import Path
import logging
from app.config import BASE_DIR, DATASET_DIR, WASTE_CLASSES

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_yolo_dataset(dataset_dir: Path = DATASET_DIR) -> Tuple[bool, Dict[str, Any]]:
    """
    Validate dataset structure, data.yaml configuration, annotations, and class counts.

    Args:
        dataset_dir (Path): Root directory of the dataset.

    Returns:
        Tuple[bool, Dict[str, Any]]: (is_valid, report_summary)
    """
    report: Dict[str, Any] = {
        "status": "PASS",
        "errors": [],
        "warnings": [],
        "train_images": 0,
        "train_labels": 0,
        "val_images": 0,
        "val_labels": 0,
        "orphaned_images": [],
        "orphaned_labels": [],
        "malformed_annotations": [],
        "class_distribution": {cid: 0 for cid in WASTE_CLASSES.keys()},
        "class_names": WASTE_CLASSES
    }

    # Ensure required subdirectories exist
    subdirs = [
        dataset_dir / "train" / "images",
        dataset_dir / "train" / "labels",
        dataset_dir / "val" / "images",
        dataset_dir / "val" / "labels"
    ]
    for sdir in subdirs:
        if not sdir.exists():
            sdir.mkdir(parents=True, exist_ok=True)
            report["warnings"].append(f"Created missing directory: {sdir.relative_to(dataset_dir)}")

    # Verify data.yaml existence
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        report["errors"].append(f"Missing configuration file: {yaml_path.name}")
        report["status"] = "FAIL"

    # Validate split datasets
    for split in ["train", "val"]:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"

        image_files = {f.stem: f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS}
        label_files = {f.stem: f for f in lbl_dir.iterdir() if f.suffix.lower() == ".txt"}

        report[f"{split}_images"] = len(image_files)
        report[f"{split}_labels"] = len(label_files)

        # Check image without label
        for stem, img_path in image_files.items():
            if stem not in label_files:
                report["orphaned_images"].append(str(img_path.relative_to(dataset_dir)))
                report["warnings"].append(f"Image without label file: {split}/images/{img_path.name}")

        # Check label without image
        for stem, lbl_path in label_files.items():
            if stem not in image_files:
                report["orphaned_labels"].append(str(lbl_path.relative_to(dataset_dir)))
                report["warnings"].append(f"Label without image file: {split}/labels/{lbl_path.name}")


        # Validate label file format & contents
        for stem, lbl_path in label_files.items():
            try:
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    lines = lf.readlines()

                for line_idx, line in enumerate(lines, 1):
                    line_clean = line.strip()
                    if not line_clean:
                        continue
                    parts = line_clean.split()
                    if len(parts) != 5:
                        err_str = f"Malformed label format in {lbl_path.name}:L{line_idx} (Expected 5 fields, got {len(parts)})"
                        report["malformed_annotations"].append(err_str)
                        report["errors"].append(err_str)
                        report["status"] = "FAIL"
                        continue

                    try:
                        class_id = int(parts[0])
                        x_center, y_center, width, height = [float(p) for p in parts[1:]]

                        if class_id not in WASTE_CLASSES:
                            err_str = f"Invalid class ID {class_id} in {lbl_path.name}:L{line_idx} (Allowed: {list(WASTE_CLASSES.keys())})"
                            report["malformed_annotations"].append(err_str)
                            report["errors"].append(err_str)
                            report["status"] = "FAIL"
                        else:
                            report["class_distribution"][class_id] += 1

                        # Bounding box bounds check (0.0 to 1.0)
                        coords = [x_center, y_center, width, height]
                        if any(c < 0.0 or c > 1.0 for c in coords):
                            err_str = f"Bounding box coordinate out of bounds (0.0-1.0) in {lbl_path.name}:L{line_idx}: {coords}"
                            report["malformed_annotations"].append(err_str)
                            report["errors"].append(err_str)
                            report["status"] = "FAIL"

                    except ValueError:
                        err_str = f"Non-numeric values in label line in {lbl_path.name}:L{line_idx}: {line_clean}"
                        report["malformed_annotations"].append(err_str)
                        report["errors"].append(err_str)
                        report["status"] = "FAIL"

            except Exception as e:
                err_str = f"Failed to read label file {lbl_path.name}: {e}"
                report["errors"].append(err_str)
                report["status"] = "FAIL"

    is_valid = (report["status"] == "PASS")
    return is_valid, report


def print_validation_report(report: Dict[str, Any]) -> None:
    """Print a clean, formatted validation report to console."""
    print("=" * 60)
    print("           YOLO DATASET VALIDATION REPORT           ")
    print("=" * 60)
    print(f"Status              : {report['status']}")
    print(f"Train Images / Labels: {report['train_images']} / {report['train_labels']}")
    print(f"Val Images / Labels  : {report['val_images']} / {report['val_labels']}")
    print("-" * 60)
    print("Class Distribution Breakdown:")
    for cid, cname in report["class_names"].items():
        count = report["class_distribution"].get(cid, 0)
        print(f"  [{cid}] {cname:<12} : {count} instances")

    if report["warnings"]:
        print("-" * 60)
        print(f"Warnings ({len(report['warnings'])}):")
        for w in report["warnings"][:10]:
            print(f"  [!] {w}")
        if len(report["warnings"]) > 10:
            print(f"  ... and {len(report['warnings']) - 10} more warnings")

    if report["errors"]:
        print("-" * 60)
        print(f"ERRORS ({len(report['errors'])}):")
        for e in report["errors"][:10]:
            print(f"  [X] {e}")
        if len(report["errors"]) > 10:
            print(f"  ... and {len(report['errors']) - 10} more errors")

    print("=" * 60)


def main() -> None:
    """CLI entry point for dataset validation."""
    is_valid, report = validate_yolo_dataset()
    print_validation_report(report)
    if not is_valid:
        logger.error("Dataset validation failed. Please fix reported errors before training.")


if __name__ == "__main__":
    main()
