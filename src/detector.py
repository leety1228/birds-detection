"""Core YOLO-based bird detection engine."""

import numpy as np
from ultralytics import YOLO
from src.config import BIRD_COCO_CLASS_ID


class BirdDetector:
    """Singleton-style YOLO detector for bird detection."""

    def __init__(self, model_path: str = "yolov8m.pt", confidence: float = 0.5,
                 iou: float = 0.45, imgsz: int = 640, device: str = None):
        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.imgsz = imgsz
        self.device = device or ("cuda" if self._cuda_available() else "cpu")
        self._model = None

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    @property
    def model(self):
        if self._model is None:
            self._model = YOLO(self.model_path)
            if self.device != "cpu":
                self._model.to(self.device)
        return self._model

    def warmup(self):
        """Run a dummy inference to warm up the model (GPU)."""
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.detect(dummy)

    def detect(self, image: np.ndarray) -> list:
        """Run bird detection on an image.

        Args:
            image: BGR image array (H, W, 3).

        Returns:
            List of (x1, y1, x2, y2, confidence) tuples for birds only.
        """
        results = self.model(image, conf=self.confidence, iou=self.iou,
                             imgsz=self.imgsz, verbose=False)

        birds = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, conf, cls in zip(boxes, confs, classes):
                if int(cls) == BIRD_COCO_CLASS_ID:
                    x1, y1, x2, y2 = box
                    birds.append((float(x1), float(y1), float(x2), float(y2), float(conf)))

        return birds
