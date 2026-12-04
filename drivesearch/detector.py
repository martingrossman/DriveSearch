from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import torch

from .config import MODEL_DIR

log = logging.getLogger(__name__)

VOCABULARY = [
    "pedestrian", "person", "car", "vehicle", "truck", "bus", "bicycle",
    "motorcycle", "traffic light", "stop sign", "dog",
    "traffic cone", "police car", "ambulance", "fire truck", "oncoming car"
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

    def detect_batch(self, images: List[Any], conf: float = 0.12) -> List[List[Dict[str, Any]]]:
        self._load()
        results = self.model.predict(images, conf=conf, imgsz=1280, device=self.device, verbose=False)
        batch_detections = []
        for result in results:
            boxes_data = []
            if result.boxes is not None and len(result.boxes):
                xyxyn = result.boxes.xyxyn.cpu().numpy()
                for i, box in enumerate(result.boxes):
                    cls_id = int(box.cls[0])
                    label = self.model.names[cls_id]
                    if label == "person":
                        label = "pedestrian"
                    elif label in ("vehicle", "oncoming car", "van", "automobile"):
                        label = "car"
                    confidence = round(float(box.conf[0]), 4)
                    coords = [round(float(c), 4) for c in xyxyn[i]]
                    boxes_data.append({
                        "label": label,
                        "confidence": confidence,
                        "box": coords,
                    })
            batch_detections.append(boxes_data)
        return batch_detections
