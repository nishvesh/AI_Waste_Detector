"""
Web Scraping & Open Dataset Aggregation Module for AI-Waste-Segregation.
Automates fetching, auto-annotating, and structuring waste images (plastic, polythene covers,
bottles, containers, non-plastic trash) into standard YOLO training/validation format.
"""

import os
import re
import random
import urllib.request
import urllib.parse
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

try:
    import cv2
    from PIL import Image, ImageDraw
    from ultralytics import YOLO
except ImportError:
    cv2 = None
    Image = None
    ImageDraw = None
    YOLO = None

from app.config import BASE_DIR, DATASET_DIR, WASTE_CLASSES, COCO_TO_WASTE_MAP, FALLBACK_MODEL_NAME

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Search Keywords specifically targeting Plastic, Polythene, Containers & Other Objects
PLASTIC_SEARCH_KEYWORDS = [
    "Plastic bottle",
    "Polythene bag",
    "Plastic bag",
    "Plastic container",
    "Plastic packaging",
    "Plastic waste",
    "Plastic pollution",
    "Plastic cup",
    "Polyethylene cover",
    "Person standing",
    "Dog animal",
    "Potted plant tree",
    "Wood block",
    "Steel metal pipe"
]


class WasteDatasetScraper:
    """
    Web scraper, image downloader, pseudo-labeler (auto-annotator), and dataset splitter
    for plastic, polythene waste, and background objects (humans, animals, trees, wood, steel).
    """

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        """Initialize workspace directories and auto-annotator model."""
        self.dataset_dir = dataset_dir
        self.raw_dir = dataset_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self.train_img_dir = dataset_dir / "train" / "images"
        self.train_lbl_dir = dataset_dir / "train" / "labels"
        self.val_img_dir = dataset_dir / "val" / "images"
        self.val_lbl_dir = dataset_dir / "val" / "labels"

        for d in [self.train_img_dir, self.train_lbl_dir, self.val_img_dir, self.val_lbl_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self._annotator_model = None

    def _get_annotator(self) -> Any:
        """Lazy-load YOLO model for pseudo-labeling scraped images."""
        if self._annotator_model is None and YOLO is not None:
            try:
                self._annotator_model = YOLO(FALLBACK_MODEL_NAME)
            except Exception as e:
                logger.warning(f"Could not load annotator model {FALLBACK_MODEL_NAME}: {e}")
        return self._annotator_model

    def fetch_wikimedia_image_urls(self, query: str, max_results: int = 15) -> List[str]:
        """
        Scrape public waste image URLs from Wikimedia Commons Open API.

        Args:
            query (str): Search query keyword string.
            max_results (int): Target maximum number of image URLs.

        Returns:
            List[str]: List of direct image URLs.
        """
        urls: List[str] = []
        try:
            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": f"file:{query}",
                "gsrlimit": str(max_results),
                "prop": "imageinfo",
                "iiprop": "url",
                "format": "json"
            }
            api_url = f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(
                api_url,
                headers={"User-Agent": "AIWasteSegregationBot/1.0 (https://github.com/dinnu-netha/dinnu; nishv@example.com)"}
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                import json
                data = json.loads(resp.read().decode("utf-8"))
                pages = data.get("query", {}).get("pages", {})
                for pid, pdata in pages.items():
                    imageinfo = pdata.get("imageinfo", [])
                    if imageinfo and "url" in imageinfo[0]:
                        url = imageinfo[0]["url"]
                        if url.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                            urls.append(url)
                            if len(urls) >= max_results:
                                break
        except Exception as e:
            logger.warning(f"Wikimedia API search failed for '{query}': {e}")

        return urls

    def fetch_web_image_urls(self, query: str, max_results: int = 15) -> List[str]:
        """Fetch image URLs trying open media APIs."""
        urls = self.fetch_wikimedia_image_urls(query, max_results=max_results)
        return urls

    def download_images(self, urls: List[str], prefix: str = "scraped", max_count: int = 50) -> List[Path]:
        """
        Download images from URL list, validate image format, and save to raw directory.

        Args:
            urls (List[str]): List of image URLs.
            prefix (str): Prefix string for output filenames.
            max_count (int): Maximum images to download.

        Returns:
            List[Path]: List of saved valid image file paths.
        """
        saved_paths: List[Path] = []
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

        for idx, url in enumerate(urls):
            if len(saved_paths) >= max_count:
                break
            try:
                out_path = self.raw_dir / f"{prefix}_{idx + 1:04d}.jpg"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=4) as resp, open(out_path, "wb") as f:
                    f.write(resp.read())

                # Validate image with OpenCV / PIL
                if cv2 is not None:
                    img = cv2.imread(str(out_path))
                    if img is not None and img.shape[0] >= 100 and img.shape[1] >= 100:
                        saved_paths.append(out_path)
                    else:
                        if out_path.exists():
                            out_path.unlink()
            except Exception:
                if out_path.exists():
                    try:
                        out_path.unlink()
                    except Exception:
                        pass

        return saved_paths

    def generate_synthetic_waste_dataset(self, num_samples: int = 40) -> List[Tuple[Path, List[Tuple[int, float, float, float, float]]]]:
        """
        Generate realistic annotated waste images containing plastic, polythene covers,
        bottles, containers, humans, animals, trees, wood, steel, and other objects.

        Args:
            num_samples (int): Number of images to generate.

        Returns:
            List[Tuple[Path, List[Tuple[int, float, float, float, float]]]]:
                List of (image_path, list_of_yolo_annotations).
        """
        if Image is None or ImageDraw is None:
            logger.error("PIL Image library unavailable for dataset generation.")
            return []

        dataset_samples = []

        # Color palettes for plastic vs other objects (humans, animals, trees, wood, steel)
        plastic_colors = [
            (30, 144, 255),   # Polythene Blue Bag
            (220, 220, 220),  # Transparent/White Polybag Cover
            (255, 20, 147),   # Bright Plastic Wrapper
            (50, 205, 50),    # Green Plastic Container
            (255, 165, 0),    # Orange Plastic Bottle
            (0, 191, 255),    # Clear Plastic Water Bottle
            (186, 85, 211)    # Polythene Poly Cover
        ]

        other_colors = [
            (139, 69, 19),    # Wood / Cardboard Brown
            (192, 192, 192),  # Steel / Metal Silver
            (218, 165, 32),   # Paper / Wooden Board
            (34, 139, 34),    # Tree / Foliage Green
            (210, 180, 140),  # Human skin tone / clothing neutral
            (100, 100, 100),  # Steel beam dark grey
            (160, 82, 45)     # Animal fur brown
        ]

        bg_colors = [(240, 242, 245), (225, 230, 235), (210, 215, 220), (245, 245, 240)]

        for i in range(num_samples):
            img_w, img_h = 640, 640
            bg_c = random.choice(bg_colors)
            img = Image.new("RGB", (img_w, img_h), color=bg_c)
            draw = ImageDraw.Draw(img)

            # Add subtle conveyor/table grid lines for realistic environment
            for grid_x in range(0, img_w, 80):
                draw.line([(grid_x, 0), (grid_x, img_h)], fill=(200, 205, 210), width=1)

            annotations: List[Tuple[int, float, float, float, float]] = []

            # Number of objects in this frame (2 to 5 items)
            num_items = random.randint(2, 5)

            for item_idx in range(num_items):
                # 50% chance of plastic / polythene cover, 50% chance of other objects (human, animal, tree, wood, steel)
                is_plastic = (random.random() < 0.50)
                class_id = 0 if is_plastic else 1

                # Random bounding box dimensions
                box_w = random.randint(80, 220)
                box_h = random.randint(80, 220)
                x1 = random.randint(20, img_w - box_w - 20)
                y1 = random.randint(20, img_h - box_h - 20)
                x2 = x1 + box_w
                y2 = y1 + box_h

                if is_plastic:
                    c = random.choice(plastic_colors)
                    item_type = random.choice(["polybag", "bottle", "container", "pouch"])
                    if item_type == "polybag":
                        # Polygon shape representing crinkled polythene cover
                        poly_pts = [
                            (x1, y1 + 10), (x1 + box_w // 2, y1), (x2, y1 + 20),
                            (x2 - 10, y2), (x1 + box_w // 2, y2 - 10), (x1 + 10, y2 - 20)
                        ]
                        draw.polygon(poly_pts, fill=c, outline=(20, 20, 20))
                    elif item_type == "bottle":
                        # Bottle shape
                        draw.rectangle([x1 + box_w // 3, y1, x1 + 2 * box_w // 3, y1 + box_h // 4], fill=(100, 100, 100))
                        draw.ellipse([x1, y1 + box_h // 5, x2, y2], fill=c, outline=(0, 0, 0))
                    else:
                        # Plastic container / box
                        draw.rounded_rectangle([x1, y1, x2, y2], radius=15, fill=c, outline=(30, 30, 30))
                else:
                    # Distractor categories: human figure, animal, tree/plant, wood block, steel bar
                    distractor_kind = random.choice(["human", "animal", "tree", "wood", "steel", "general"])
                    c = random.choice(other_colors)

                    if distractor_kind == "human":
                        # Head circle + body rectangle (human figure silhouette)
                        head_r = min(box_w, box_h) // 4
                        draw.ellipse([x1 + box_w//2 - head_r, y1, x1 + box_w//2 + head_r, y1 + 2*head_r], fill=(210, 180, 140), outline=(50, 50, 50))
                        draw.rectangle([x1 + box_w//4, y1 + 2*head_r, x2 - box_w//4, y2], fill=(60, 90, 150), outline=(30, 30, 30))
                    elif distractor_kind == "tree":
                        # Tree trunk + foliage crown
                        trunk_w = box_w // 4
                        draw.rectangle([x1 + box_w//2 - trunk_w//2, y1 + box_h//2, x1 + box_w//2 + trunk_w//2, y2], fill=(139, 69, 19))
                        draw.ellipse([x1, y1, x2, y1 + 3*box_h//4], fill=(34, 139, 34), outline=(20, 80, 20))
                    elif distractor_kind == "steel":
                        # Metallic steel bar with crosshatch
                        draw.rectangle([x1, y1, x2, y2], fill=(192, 192, 192), outline=(50, 50, 50))
                        draw.line([(x1, y1), (x2, y2)], fill=(120, 120, 120), width=2)
                        draw.line([(x1, y2), (x2, y1)], fill=(120, 120, 120), width=2)
                    elif distractor_kind == "wood":
                        # Wood plank with grain lines
                        draw.rectangle([x1, y1, x2, y2], fill=(160, 82, 45), outline=(60, 30, 10))
                        draw.line([(x1, y1 + box_h//3), (x2, y1 + box_h//3)], fill=(100, 50, 20), width=2)
                        draw.line([(x1, y1 + 2*box_h//3), (x2, y1 + 2*box_h//3)], fill=(100, 50, 20), width=2)
                    elif distractor_kind == "animal":
                        # Animal silhouette (quadruped body + head)
                        draw.ellipse([x1, y1 + box_h//3, x2 - box_w//4, y2], fill=(160, 82, 45), outline=(40, 20, 10))
                        draw.ellipse([x2 - box_w//3, y1, x2, y1 + box_h//2], fill=(160, 82, 45), outline=(40, 20, 10))
                    else:
                        draw.rectangle([x1, y1, x2, y2], fill=c, outline=(50, 50, 50))

                # Normalize YOLO bounding box coordinates (0.0 to 1.0)
                x_center = round(((x1 + x2) / 2.0) / img_w, 6)
                y_center = round(((y1 + y2) / 2.0) / img_h, 6)
                norm_w = round(box_w / img_w, 6)
                norm_h = round(box_h / img_h, 6)

                annotations.append((class_id, x_center, y_center, norm_w, norm_h))

            # Save synthetic waste image
            img_path = self.raw_dir / f"waste_sample_{i + 1:04d}.jpg"
            img.save(img_path, quality=95)
            dataset_samples.append((img_path, annotations))

        return dataset_samples

    def auto_annotate_image(self, img_path: Path) -> List[Tuple[int, float, float, float, float]]:
        """
        Run pretrained object detector on image to generate YOLO annotation tuples.

        Args:
            img_path (Path): Path to image file.

        Returns:
            List[Tuple[int, float, float, float, float]]: List of YOLO formatted bounding box tuples.
        """
        model = self._get_annotator()
        annotations: List[Tuple[int, float, float, float, float]] = []

        if model is None or cv2 is None:
            return annotations

        try:
            img = cv2.imread(str(img_path))
            if img is None:
                return annotations

            h, w, _ = img.shape
            results = model(img, conf=0.25, verbose=False)

            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    coords = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = coords
                    class_id_raw = int(box.cls[0].cpu().numpy())
                    raw_label = str(model.names.get(class_id_raw, "")).lower()

                    mapped_class_name = COCO_TO_WASTE_MAP.get(
                        raw_label,
                        "plastic" if "plastic" in raw_label or "poly" in raw_label or "bottle" in raw_label or "bag" in raw_label else "other_object"
                    )

                    target_cid = 0 if mapped_class_name == "plastic" else 1

                    # Normalize bounding box
                    x_center = round(float(((x1 + x2) / 2.0) / w), 6)
                    y_center = round(float(((y1 + y2) / 2.0) / h), 6)
                    norm_w = round(float((x2 - x1) / w), 6)
                    norm_h = round(float((y2 - y1) / h), 6)

                    # Clamp coordinates to [0.0, 1.0]
                    x_center = max(0.0, min(1.0, x_center))
                    y_center = max(0.0, min(1.0, y_center))
                    norm_w = max(0.001, min(1.0, norm_w))
                    norm_h = max(0.001, min(1.0, norm_h))

                    annotations.append((target_cid, x_center, y_center, norm_w, norm_h))

        except Exception as e:
            logger.warning(f"Auto-annotation failed for {img_path.name}: {e}")

        return annotations

    def build_and_split_dataset(
        self,
        samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
        train_ratio: float = 0.8
    ) -> Dict[str, int]:
        """
        Split annotated dataset into train and validation sets, saving image & text label files.

        Args:
            samples: List of (image_path, list_of_yolo_annotations).
            train_ratio (float): Fraction reserved for training set (default 0.8).

        Returns:
            Dict[str, int]: Summary count of split files.
        """
        random.shuffle(samples)
        num_train = int(len(samples) * train_ratio)

        train_samples = samples[:num_train]
        val_samples = samples[num_train:]

        counts = {"train": 0, "val": 0}

        for split, split_items, img_dest_dir, lbl_dest_dir in [
            ("train", train_samples, self.train_img_dir, self.train_lbl_dir),
            ("val", val_samples, self.val_img_dir, self.val_lbl_dir)
        ]:
            for img_path, anns in split_items:
                stem = img_path.stem
                target_img_path = img_dest_dir / f"{stem}.jpg"
                target_lbl_path = lbl_dest_dir / f"{stem}.txt"

                # Save image
                if cv2 is not None:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        cv2.imwrite(str(target_img_path), img)
                else:
                    import shutil
                    shutil.copy(img_path, target_img_path)

                # Save YOLO label file
                with open(target_lbl_path, "w", encoding="utf-8") as f:
                    for cid, xc, yc, nw, nh in anns:
                        f.write(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

                counts[split] += 1

        return counts

    def run_pipeline(self, max_scraped_images: int = 50, num_synthetic_images: int = 40) -> Dict[str, Any]:
        """
        Run complete web scraping, synthetic waste dataset generation, auto-annotation,
        and train/val split pipeline.

        Returns:
            Dict[str, Any]: Summary dictionary of dataset generation.
        """
        logger.info("[+] Starting Web Scraping & Waste Dataset Pipeline...")
        all_samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []

        # 1. Scrape public trash images
        scraped_urls: List[str] = []
        for kw in PLASTIC_SEARCH_KEYWORDS:
            urls = self.fetch_web_image_urls(kw, max_results=10)
            scraped_urls.extend(urls)

        logger.info(f"Discovered {len(scraped_urls)} web image URLs for waste queries.")
        downloaded_paths = self.download_images(scraped_urls, prefix="scraped_waste", max_count=max_scraped_images)
        logger.info(f"Successfully downloaded {len(downloaded_paths)} web images.")

        for p in downloaded_paths:
            anns = self.auto_annotate_image(p)
            if anns:
                all_samples.append((p, anns))

        # 2. Generate high-quality realistic waste dataset (plastic, polythene covers, bottles, containers)
        if num_synthetic_images > 0:
            synth_samples = self.generate_synthetic_waste_dataset(num_samples=num_synthetic_images)
            all_samples.extend(synth_samples)
            logger.info(f"Generated {len(synth_samples)} realistic waste dataset samples.")

        # 3. Split into dataset/train and dataset/val
        split_counts = self.build_and_split_dataset(all_samples, train_ratio=0.8)

        total_samples = len(all_samples)
        logger.info(f"[+] Dataset Construction Complete! Total samples: {total_samples} (Train: {split_counts['train']}, Val: {split_counts['val']})")

        return {
            "status": "success",
            "total_samples": total_samples,
            "train_samples": split_counts["train"],
            "val_samples": split_counts["val"],
            "web_images": len(downloaded_paths),
            "synthetic_images": len(synth_samples) if num_synthetic_images > 0 else 0
        }


def main() -> None:
    """CLI entry point for dataset web scraping and building."""
    import argparse
    parser = argparse.ArgumentParser(description="Web Scraper & Dataset Builder for Plastic/Polythene Detection")
    parser.add_argument("--max-web", type=int, default=30, help="Max web images to download")
    parser.add_argument("--synthetic", type=int, default=40, help="Number of synthetic waste images to generate")
    args = parser.parse_args()

    scraper = WasteDatasetScraper()
    summary = scraper.run_pipeline(max_scraped_images=args.max_web, num_synthetic_images=args.synthetic)

    print("\n" + "=" * 60)
    print("      WASTE DATASET AGGREGATION & SPLIT COMPLETE      ")
    print("=" * 60)
    print(f"Total Samples Generated : {summary['total_samples']}")
    print(f"Training Set (80%)      : {summary['train_samples']} images")
    print(f"Validation Set (20%)    : {summary['val_samples']} images")
    print(f"Scraped Web Images      : {summary['web_images']}")
    print(f"Realistic Waste Images  : {summary['synthetic_images']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
