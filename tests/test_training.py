"""
Unit tests for training/train.py module safeguards and dataset pre-checks.
"""

from pathlib import Path
from training.train import train_waste_model


def test_train_waste_model_no_data(tmp_path):
    """Verify train_waste_model pre-check handles empty dataset directory safely."""
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    (ds_dir / "data.yaml").write_text("train: train/images\nval: val/images\nnames:\n  0: plastic\n")

    result = train_waste_model(epochs=1, dataset_yaml=ds_dir / "data.yaml")
    assert result["status"] in ("no_data", "error")
    assert "message" in result


def test_train_waste_model_invalid_dataset(tmp_path):
    """Verify train_waste_model halts training if pre-training dataset validation fails."""
    ds_dir = tmp_path / "corrupt_ds"
    img_dir = ds_dir / "train" / "images"
    lbl_dir = ds_dir / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    # Invalid annotation line
    (lbl_dir / "item.txt").write_text("invalid line format\n")
    (img_dir / "item.jpg").touch()

    result = train_waste_model(epochs=1, dataset_yaml=ds_dir / "data.yaml")
    assert result["status"] == "error"
    assert "Pre-training dataset validation failed" in result["message"]
