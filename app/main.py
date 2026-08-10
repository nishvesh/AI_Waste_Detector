"""
Main CLI entry point for AI-Waste-Segregation.
Allows testing detection pipelines on webcam, image, or video sources.
"""

import sys
import argparse
from pathlib import Path
from app.config import CONFIDENCE_THRESHOLD, BASE_DIR, OUTPUT_DIR
from detection.detector import WasteDetector
from detection.video_processor import VideoProcessor, VIDEO_EXTENSIONS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main() -> None:
    """CLI entry point for running waste detection."""
    parser = argparse.ArgumentParser(description="AI Waste Detection & Segregation CLI")
    parser.add_argument("--source", type=str, default="webcam", help="Source: webcam, video path, or image path")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="Confidence threshold (0.0 - 1.0)")
    parser.add_argument("--output", type=str, default=None, help="Optional output path for annotated media")
    parser.add_argument("--show", action="store_true", help="Display real-time OpenCV window during processing")

    args = parser.parse_args()
    print(f"[+] AI Waste Segregation System CLI")
    print(f"[+] Selected Source: {args.source}")
    print(f"[+] Confidence Threshold: {args.conf}")

    detector = WasteDetector(conf_threshold=args.conf)
    source_path = Path(args.source)

    if source_path.is_file() and source_path.suffix.lower() in IMAGE_EXTENSIONS:
        out_path = args.output or str(OUTPUT_DIR / f"annotated_{source_path.name}")
        print(f"[+] Processing Image File: {source_path}")
        annotated, detections = detector.detect_image_file(str(source_path), output_path=out_path, conf_threshold=args.conf)

        print(f"[+] Detections Found: {len(detections)}")
        for idx, det in enumerate(detections, 1):
            print(f"    {idx}. Class: {det['class_name'].upper()} | Conf: {det['confidence']*100:.1f}% | Box: {det['box']}")
        if annotated is not None:
            print(f"[+] Annotated image successfully saved to: {out_path}")

    elif (source_path.is_file() and source_path.suffix.lower() in VIDEO_EXTENSIONS) or args.source in ("webcam", "0"):
        out_path = args.output
        if out_path is None and source_path.is_file():
            out_path = str(OUTPUT_DIR / f"annotated_{source_path.name}")

        # Default to showing GUI window for live webcam streams unless suppressed
        show_window = args.show if not (args.source in ("webcam", "0")) else True

        processor = VideoProcessor(detector=detector)
        print(f"[+] Processing Video/Camera Source: {args.source}")
        if args.source in ("webcam", "0"):
            print(f"[+] Press 'Q' in the camera window to stop the live webcam stream.")

        summary = processor.process_video(
            source=args.source,
            output_path=out_path,
            conf_threshold=args.conf,
            show_window=show_window
        )
        if summary.get("status") == "error":
            print(f"[!] ERROR: {summary.get('message')}")
        else:
            print(f"[+] Video/Camera Stream Finished!")
            print(f"    - Processed Frames: {summary.get('processed_frames', 0)}")
            print(f"    - Total Detections: {summary.get('total_detections', 0)}")
            print(f"    - Average FPS: {summary.get('average_fps', 0.0)}")
            if summary.get("output_path"):
                print(f"    - Saved Output Video: {summary['output_path']}")


    else:
        print(f"[!] Source '{args.source}' not recognized as a valid image/video file or 'webcam'.")

if __name__ == "__main__":
    main()


