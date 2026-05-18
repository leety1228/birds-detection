"""Video file and camera stream real-time detection."""

import os
import time
import cv2
from src.detector import BirdDetector
from src.alert import AlertManager
from src.utils import draw_boxes, is_powerline_zone, ensure_dir
from src.config import VIDEO_FRAME_SKIP


def process_video(detector: BirdDetector, source, alert_manager: AlertManager = None,
                  output_path: str = None, display: bool = True,
                  frame_skip: int = VIDEO_FRAME_SKIP, powerline_check: bool = False):
    """Process a video file, webcam, or RTSP stream for bird detection.

    Args:
        detector: Configured BirdDetector instance.
        source: File path, camera index (int), or RTSP URL (str).
        alert_manager: Optional AlertManager for alerting on detections.
        output_path: Optional path to save annotated output video.
        display: Whether to show the real-time display window.
        frame_skip: Process every Nth frame (1 = every frame).
        powerline_check: Highlight detections in power-line zone.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        ensure_dir(os.path.dirname(output_path) or ".")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps / frame_skip, (width, height))

    source_name = f"cam_{source}" if isinstance(source, int) else os.path.basename(str(source))
    print(f"Processing: {source_name} ({width}x{height}, {fps:.1f} fps)")
    print("Press 'q' to quit, 'p' to toggle powerline mode, 'a' to toggle alerts.\n")

    frame_idx = 0
    alert_enabled = alert_manager is not None
    detection_cache = []  # hold detections for skipped frames

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            if frame_idx % frame_skip == 0:
                birds = detector.detect(frame)
                detection_cache = birds
            else:
                birds = detection_cache

            frame_height = frame.shape[0]
            on_wire_flags = ([is_powerline_zone((x1, y1, x2, y2), frame_height)
                              for (x1, y1, x2, y2, _) in birds]
                             if powerline_check and birds else None)
            annotated = draw_boxes(frame, birds, on_wire_flags)

            # FPS counter
            cv2.putText(annotated, f"Frame: {frame_idx}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated, f"Birds: {len(birds)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if birds else (0, 255, 0), 2)

            # Alert
            if birds and alert_enabled and alert_manager:
                alert_manager.trigger(annotated, birds, source_name)

            if writer:
                writer.write(annotated)

            if display:
                cv2.imshow("Bird Detection - Video Stream", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    powerline_check = not powerline_check
                    print(f"Powerline mode: {'ON' if powerline_check else 'OFF'}")
                elif key == ord('a'):
                    alert_enabled = not alert_enabled
                    print(f"Alerts: {'ON' if alert_enabled else 'OFF'}")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    print(f"Finished. Processed {frame_idx} frames.")
    if output_path:
        print(f"Output saved to {output_path}")


def process_camera(detector: BirdDetector, camera_index: int = 0,
                   alert_manager: AlertManager = None, **kwargs):
    """Convenience wrapper for webcam processing."""
    return process_video(detector, camera_index, alert_manager=alert_manager, **kwargs)
