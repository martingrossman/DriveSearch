from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import torch

from .config import MODEL_DIR

log = logging.getLogger(__name__)

VOCABULARY = [
    "pedestrian", "person", "car", "truck", "bus", "bicycle",
    "motorcycle", "traffic light", "stop sign", "dog",
    "traffic cone", "police car", "ambulance", "fire truck"
]


class Detector:
    def __init__(self, device: str = "auto"):
        self.device = device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        from ultralytics import YOLO

        model_path = MODEL_DIR / "yolov8s-worldv2.pt"
        if model_path.exists():
            self.model = YOLO(str(model_path))
        else:
            self.model = YOLO("yolov8s-worldv2.pt")
        self.model.set_classes(VOCABULARY)

    def detect_batch(self, images: List[Any], conf: float = 0.15) -> List[Dict[str, tuple[int, float]]]:
        self._load()
        results = self.model.predict(images, conf=conf, device=self.device, verbose=False)
        batch_detections = []
        for result in results:
            counts = {}
            max_confs = {}
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                confidence = float(box.conf[0])
                counts[label] = counts.get(label, 0) + 1
                max_confs[label] = max(max_confs.get(label, 0.0), confidence)

            # Map person to pedestrian seamlessly
            if "person" in counts and "pedestrian" not in counts:
                counts["pedestrian"] = counts["person"]
                max_confs["pedestrian"] = max_confs["person"]

            batch_detections.append({
                label: (counts[label], max_confs[label])
                for label in counts
            })
        return batch_detections
