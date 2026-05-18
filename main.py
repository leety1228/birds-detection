#!/usr/bin/env python3
"""Bird Detection System - CLI entry point.

Usage:
    python main.py image --input bird.jpg [--output result.jpg] [--show] [--powerline]
    python main.py video --input video.mp4 [--output out.mp4] [--alert] [--powerline]
    python main.py camera [--camera 0] [--alert] [--powerline]
"""

import argparse
import sys
from src.config import (DEFAULT_MODEL, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
                        INPUT_SIZE, SNAPSHOT_DIR, LOG_DIR, OUTPUT_DIR,
                        ALERT_COOLDOWN_SECONDS, VIDEO_FRAME_SKIP)
from src.detector import BirdDetector
from src.alert import AlertManager
from src.image_processor import process_image
from src.video_processor import process_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bird Detection System - YOLOv8-based detection for images, video, and live streams")
    sub = parser.add_subparsers(dest="command", required=True)

    # Common args
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=DEFAULT_MODEL, help=f"YOLO model (default: {DEFAULT_MODEL})")
    common.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD,
                        help=f"Confidence threshold (default: {CONFIDENCE_THRESHOLD})")
    common.add_argument("--iou", type=float, default=IOU_THRESHOLD,
                        help=f"IoU threshold (default: {IOU_THRESHOLD})")
    common.add_argument("--imgsz", type=int, default=INPUT_SIZE,
                        help=f"Input image size (default: {INPUT_SIZE})")
    common.add_argument("--device", default=None, help="Device: cuda / cpu / mps (auto-detect if omitted)")

    # Image subcommand
    img = sub.add_parser("image", parents=[common], help="Detect birds in a single image")
    img.add_argument("--input", required=True, help="Path to input image")
    img.add_argument("--output", default=None, help="Path to save annotated image")
    img.add_argument("--show", action="store_true", help="Display result window")
    img.add_argument("--powerline", action="store_true", help="Highlight power-line zone detections")

    # Video subcommand
    vid = sub.add_parser("video", parents=[common], help="Detect birds in a video file")
    vid.add_argument("--input", required=True, help="Path to input video file")
    vid.add_argument("--output", default=None, help="Path to save annotated video")
    vid.add_argument("--no-display", action="store_true", help="Hide real-time display")
    vid.add_argument("--alert", action="store_true", help="Enable detection alerts")
    vid.add_argument("--powerline", action="store_true", help="Highlight power-line zone detections")
    vid.add_argument("--frame-skip", type=int, default=VIDEO_FRAME_SKIP,
                     help=f"Process every Nth frame (default: {VIDEO_FRAME_SKIP})")

    # Camera subcommand
    cam = sub.add_parser("camera", parents=[common], help="Real-time camera stream detection")
    cam.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    cam.add_argument("--output", default=None, help="Path to save annotated video")
    cam.add_argument("--no-display", action="store_true", help="Hide real-time display")
    cam.add_argument("--alert", action="store_true", help="Enable detection alerts")
    cam.add_argument("--powerline", action="store_true", help="Highlight power-line zone detections")
    cam.add_argument("--frame-skip", type=int, default=VIDEO_FRAME_SKIP,
                     help=f"Process every Nth frame (default: {VIDEO_FRAME_SKIP})")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    detector = BirdDetector(
        model_path=args.model,
        confidence=args.confidence,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )

    print(f"Model: {args.model} | Device: {detector.device} | Confidence: {args.confidence}")
    detector.warmup()
    print("Model loaded and ready.\n")

    alert_mgr = None
    if getattr(args, "alert", False):
        alert_mgr = AlertManager(log_dir=LOG_DIR, snapshot_dir=SNAPSHOT_DIR)
        print("Alert system enabled.")

    try:
        if args.command == "image":
            process_image(detector, args.input, args.output, args.show, args.powerline)

        elif args.command == "video":
            process_video(
                detector, args.input,
                alert_manager=alert_mgr,
                output_path=args.output,
                display=not args.no_display,
                frame_skip=args.frame_skip,
                powerline_check=args.powerline,
            )

        elif args.command == "camera":
            process_video(
                detector, args.camera,
                alert_manager=alert_mgr,
                output_path=args.output,
                display=not args.no_display,
                frame_skip=args.frame_skip,
                powerline_check=args.powerline,
            )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
