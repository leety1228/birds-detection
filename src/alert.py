"""Alert management system for bird detection."""

import json
import os
import time
import cv2
from datetime import datetime
from src.config import ALERT_COOLDOWN_SECONDS, ALERT_SOUND_ENABLED, ALERT_SOUND_FILE
from src.utils import ensure_dir, timestamp_filename


class AlertManager:
    """Manages detection alerts with cooldown, logging, snapshots, and optional sound."""

    def __init__(self, log_dir: str, snapshot_dir: str,
                 cooldown: float = ALERT_COOLDOWN_SECONDS,
                 sound_enabled: bool = ALERT_SOUND_ENABLED,
                 sound_file: str = ALERT_SOUND_FILE):
        ensure_dir(log_dir)
        ensure_dir(snapshot_dir)
        self.log_dir = log_dir
        self.snapshot_dir = snapshot_dir
        self.cooldown = cooldown
        self.sound_enabled = sound_enabled
        self.sound_file = sound_file
        self._last_alert_time = 0
        self._log_path = os.path.join(log_dir, "alerts.log")

    def trigger(self, frame, detections: list, source: str = "unknown") -> dict:
        """Fire an alert if cooldown has elapsed.

        Returns the alert record dict, or None if suppressed by cooldown.
        """
        now = time.time()
        if now - self._last_alert_time < self.cooldown:
            return None
        self._last_alert_time = now

        timestamp = datetime.now().isoformat()
        bird_count = len(detections)
        max_conf = max(d[4] for d in detections) if detections else 0
        avg_conf = sum(d[4] for d in detections) / bird_count if bird_count else 0

        record = {
            "timestamp": timestamp,
            "source": source,
            "bird_count": bird_count,
            "max_confidence": round(max_conf, 4),
            "avg_confidence": round(avg_conf, 4),
            "detections": [
                {"bbox": [round(d[0]), round(d[1]), round(d[2]), round(d[3])],
                 "confidence": round(d[4], 4)}
                for d in detections
            ]
        }

        self._log(record)
        self._console_alert(record)
        self._save_snapshot(frame, bird_count, max_conf)
        if self.sound_enabled:
            self._play_sound()

        return record

    def _log(self, record: dict):
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _console_alert(self, record: dict):
        ts = record["timestamp"][:19]
        count = record["bird_count"]
        avg = record["avg_confidence"]
        print(f"\n{'='*50}")
        print(f"[ALERT] {ts} | Birds detected: {count} | Avg conf: {avg:.2%}")
        print(f"  Source: {record['source']}")
        for i, d in enumerate(record["detections"], 1):
            bbox = d["bbox"]
            print(f"  Bird {i}: bbox={bbox} conf={d['confidence']:.2%}")
        print(f"{'='*50}\n")

    def _save_snapshot(self, frame, bird_count: int, max_conf: float):
        fname = f"alert_{timestamp_filename()}_birds{int(bird_count)}_conf{max_conf:.2f}.jpg"
        path = os.path.join(self.snapshot_dir, fname)
        cv2.imwrite(path, frame)

    def _play_sound(self):
        try:
            from playsound import playsound
            if os.path.exists(self.sound_file):
                playsound(self.sound_file, block=False)
        except Exception:
            pass
