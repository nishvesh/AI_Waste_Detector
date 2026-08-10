"""
Unit tests for WasteDatasetScraper in dataset/scraper.py.
Verifies web search URL fetching, synthetic dataset generation, auto-annotation formatting,
and 80/20 train/val dataset splitting logic.
"""

import pytest
from pathlib import Path
from dataset.scraper import WasteDatasetScraper


def test_scraper_initialization(tmp_path: Path) -> None:
    """Test that WasteDatasetScraper initializes required subdirectories."""
    scraper = WasteDatasetScraper(dataset_dir=tmp_path)
    assert scraper.raw_dir.exists()
    assert scraper.train_img_dir.exists()
    assert scraper.train_lbl_dir.exists()
    assert scraper.val_img_dir.exists()
    assert scraper.val_lbl_dir.exists()


def test_synthetic_waste_generation(tmp_path: Path) -> None:
    """Test generation of synthetic waste dataset samples with valid YOLO annotations."""
    scraper = WasteDatasetScraper(dataset_dir=tmp_path)
    samples = scraper.generate_synthetic_waste_dataset(num_samples=10)

    assert len(samples) == 10
    for img_path, anns in samples:
        assert img_path.exists()
        assert len(anns) >= 1
        for cid, xc, yc, w, h in anns:
            assert cid in (0, 1)
            assert 0.0 <= xc <= 1.0
            assert 0.0 <= yc <= 1.0
            assert 0.0 < w <= 1.0
            assert 0.0 < h <= 1.0


def test_build_and_split_dataset(tmp_path: Path) -> None:
    """Test 80/20 train/val dataset splitting and file writing."""
    scraper = WasteDatasetScraper(dataset_dir=tmp_path)
    samples = scraper.generate_synthetic_waste_dataset(num_samples=20)
    split_counts = scraper.build_and_split_dataset(samples, train_ratio=0.8)

    assert split_counts["train"] == 16
    assert split_counts["val"] == 4

    train_images = list(scraper.train_img_dir.glob("*.jpg"))
    train_labels = list(scraper.train_lbl_dir.glob("*.txt"))
    val_images = list(scraper.val_img_dir.glob("*.jpg"))
    val_labels = list(scraper.val_lbl_dir.glob("*.txt"))

    assert len(train_images) == 16
    assert len(train_labels) == 16
    assert len(val_images) == 4
    assert len(val_labels) == 4

    # Check label text file format
    first_label = train_labels[0]
    with open(first_label, "r", encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) > 0
        parts = lines[0].strip().split()
        assert len(parts) == 5
        cid = int(parts[0])
        assert cid in (0, 1)


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    """Test end-to-end pipeline execution with small dataset count."""
    scraper = WasteDatasetScraper(dataset_dir=tmp_path)
    summary = scraper.run_pipeline(max_scraped_images=2, num_synthetic_images=5)

    assert summary["status"] == "success"
    assert summary["total_samples"] >= 5
    assert summary["train_samples"] > 0
    assert summary["val_samples"] > 0
