"""Static image detection and annotation."""

import os
import cv2
import numpy as np
from src.detector import BirdDetector
from src.utils import draw_boxes, is_powerline_zone, ensure_dir


def process_image(detector: BirdDetector, image_path: str, output_path: str = None,
                  show: bool = False, powerline_check: bool = False) -> list:
    """Detect birds in a single image, annotate, and optionally save/display.

    Args:
        detector: Configured BirdDetector instance.
        image_path: Path to input image.
        output_path: Path to save annotated image (optional).
        show: If True, display the result in a window.
        powerline_check: If True, highlight detections in power-line zone.

    Returns:
        List of detections (x1, y1, x2, y2, conf).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    birds = detector.detect(image)

    if not birds:
        print(f"No birds detected in {image_path}")
        return []

    frame_height = image.shape[0]
    on_wire_flags = [is_powerline_zone((x1, y1, x2, y2), frame_height)
                     for (x1, y1, x2, y2, _) in birds] if powerline_check else None
    annotated = draw_boxes(image, birds, on_wire_flags)

    if output_path:
        ensure_dir(os.path.dirname(output_path) or ".")
        cv2.imwrite(output_path, annotated)
        print(f"Annotated image saved to {output_path}")

    if show:
        cv2.imshow("Bird Detection", annotated)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"Detected {len(birds)} bird(s):")
    for i, (x1, y1, x2, y2, conf) in enumerate(birds, 1):
        wire_tag = " [WIRE]" if (on_wire_flags and on_wire_flags[i - 1]) else ""
        print(f"  Bird {i}: bbox=({int(x1)},{int(y1)},{int(x2)},{int(y2)}) "
              f"conf={conf:.2%}{wire_tag}")

    return birds
