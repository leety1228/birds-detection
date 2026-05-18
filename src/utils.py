"""Utility functions for drawing, file I/O, and formatting."""

import os
import cv2
import numpy as np
from datetime import datetime


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def format_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def timestamp_filename() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def draw_boxes(image: np.ndarray, detections: list, is_powerline: list = None) -> np.ndarray:
    """Draw bounding boxes and confidence labels on the image.

    Args:
        image: BGR image array.
        detections: list of (x1, y1, x2, y2, confidence) tuples.
        is_powerline: optional list of bools marking power-line-zone detections.

    Returns:
        Annotated image array.
    """
    result = image.copy()
    if is_powerline is None:
        is_powerline = [False] * len(detections)

    for (x1, y1, x2, y2, conf), on_wire in zip(detections, is_powerline):
        color = (0, 0, 255) if on_wire else (0, 255, 0)  # red = powerline, green = normal
        cv2.rectangle(result, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        label = f"Bird {conf:.2f}"
        if on_wire:
            label += " [WIRE]"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result, (int(x1), int(y1) - th - 6), (int(x1) + tw + 4, int(y1)), color, -1)
        cv2.putText(result, label, (int(x1) + 2, int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return result


def is_powerline_zone(box: tuple, frame_height: int, y_max_ratio: float = 0.6) -> bool:
    """Check if a detection box is in the upper portion of frame (likely power lines)."""
    _, y1, _, y2 = box
    center_y = (y1 + y2) / 2
    return center_y < frame_height * y_max_ratio
