"""
Custom YOLO Training Pipeline for AI-Waste-Segregation.
Automates dataset pre-validation, transfer learning from pretrained YOLOv8,
hyperparameter configuration (epochs, image size, batch size, device),
validation metric reporting, and safe copying of best model weights to models/waste_detector.pt.
"""

import shutil
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from app.config import BASE_DIR, DATASET_DIR, DEFAULT_MODEL_PATH, FALLBACK_MODEL_NAME
from dataset.validate_dataset import validate_yolo_dataset, print_validation_report

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def train_waste_model(
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: Optional[str] = None,
    base_model: str = FALLBACK_MODEL_NAME,
    dataset_yaml: Path = DATASET_DIR / "data.yaml",
    target_model_path: Path = DEFAULT_MODEL_PATH,
    force_overwrite: bool = False
) -> Dict[str, Any]:
    """
    Validate dataset and train a custom YOLO object detection model.

    Args:
        epochs (int): Number of training epochs.
        imgsz (int): Input image resolution.
        batch (int): Training batch size.
        device (Optional[str]): Training hardware device ('cpu', '0', etc.).
        base_model (str): Pretrained starting weights.
        dataset_yaml (Path): Path to dataset data.yaml file.
        target_model_path (Path): Path to save best model weights.
        force_overwrite (bool): Whether to overwrite existing target model weights without backup.

    Returns:
        Dict[str, Any]: Summary dictionary containing training status and metrics.
    """
    logger.info("[+] Step 1: Initiating pre-training dataset validation...")
    target_ds_dir = dataset_yaml.parent if dataset_yaml else DATASET_DIR
    is_valid, val_report = validate_yolo_dataset(dataset_dir=target_ds_dir)

    if not is_valid:
        err_msg = "Pre-training dataset validation failed. Fix dataset errors before training."
        logger.error(err_msg)
        return {"status": "error", "message": err_msg, "report": val_report}

    if val_report.get("train_images", 0) == 0:
        warn_msg = (
            "No training images found in dataset/train/images.\n"
            "To train a custom waste detection model:\n"
            "1. Add annotated images to dataset/train/images and dataset/train/labels\n"
            "2. Add validation images to dataset/val/images and dataset/val/labels\n"
            "3. Run: python -m training.train --epochs 50 --imgsz 640"
        )
        logger.warning(warn_msg)
        return {"status": "no_data", "message": warn_msg, "report": val_report}

    if YOLO is None:
        err_msg = "Ultralytics library is not installed."
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}

    logger.info(f"[+] Step 2: Loading base model weights: {base_model}")
    model = YOLO(base_model)

    runs_dir = BASE_DIR / "runs" / "train"
    project_dir = str(runs_dir)

    logger.info(f"[+] Step 3: Starting YOLO model training ({epochs} epochs, imgsz={imgsz}, batch={batch})...")
    try:
        results = model.train(
            data=str(dataset_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device if device else "",
            project=project_dir,
            name="waste_detector_run",
            exist_ok=True,
            verbose=True
        )

        # Locate trained best weights
        best_weights = runs_dir / "waste_detector_run" / "weights" / "best.pt"
        if not best_weights.exists():
            err_msg = f"Training finished, but best weights file was not found at {best_weights}"
            logger.error(err_msg)
            return {"status": "error", "message": err_msg}

        # Backup existing target model if present
        if target_model_path.exists() and not force_overwrite:
            backup_path = target_model_path.parent / "waste_detector_backup.pt"
            shutil.copy(target_model_path, backup_path)
            logger.info(f"Existing model backed up to: {backup_path}")

        # Copy best trained weights to target location
        target_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_weights, target_model_path)
        logger.info(f"[+] Best trained model saved to: {target_model_path}")

        # Extract actual metrics from results
        metrics = {}
        if hasattr(results, "results_dict") and isinstance(results.results_dict, dict): # type: ignore
            metrics = {
                "precision": round(results.results_dict.get("metrics/precision(B)", 0.0), 4),
                "recall": round(results.results_dict.get("metrics/recall(B)", 0.0), 4),
                "mAP50": round(results.results_dict.get("metrics/mAP50(B)", 0.0), 4),
                "mAP50-95": round(results.results_dict.get("metrics/mAP50-95(B)", 0.0), 4)
            }

        return {
            "status": "success",
            "best_weights": str(target_model_path),
            "metrics": metrics
        }

    except Exception as e:
        logger.error(f"Error occurred during model training: {e}")
        return {"status": "error", "message": str(e)}


def main() -> None:
    """CLI entry point for training custom YOLO waste model."""
    parser = argparse.ArgumentParser(description="Custom YOLO Waste Detection Model Trainer")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution size (default 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default 16)")
    parser.add_argument("--device", type=str, default="", help="Hardware device ('cpu', '0', etc.)")
    parser.add_argument("--force", action="store_true", help="Force overwrite of existing model weights without backup")

    args = parser.parse_args()
    summary = train_waste_model(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        force_overwrite=args.force
    )

    if summary["status"] == "success":
        print("[+] Training completed successfully!")
        print(f"    - Best Model Path: {summary.get('best_weights')}")
        print("    - Metrics:")
        for m_name, m_val in summary.get("metrics", {}).items():
            print(f"      * {m_name}: {m_val}")
    elif summary["status"] == "no_data":
        print(f"[!] {summary.get('message')}")
    else:
        print(f"[X] Training Failed: {summary.get('message')}")


if __name__ == "__main__":
    main()
