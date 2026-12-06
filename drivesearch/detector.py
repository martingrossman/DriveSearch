from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from .config import MODEL_DIR

VOCABULARY = [
    "pedestrian", "person", "car", "vehicle", "truck", "bus", "bicycle",
    "motorcycle", "traffic light", "stop sign", "dog",
    "traffic cone", "police car", "ambulance", "fire truck", "oncoming car"
]

# Prompt classes that are saved under another label. Only LABELS ever appear in the index.
STORED_AS = {"person": "pedestrian", "vehicle": "car", "oncoming car": "car"}
LABELS = [word for word in VOCABULARY if word not in STORED_AS]

VEHICLES = {"car", "truck", "bus", "motorcycle", "ambulance", "police car", "fire truck"}

DETECTOR_MODES = ("single", "fog")


def combine_detections(original, enhanced):
    """Keep the most confident box for overlapping detections of the same class."""
    boxes = original + enhanced
    if len(boxes) < 2:
        return boxes
    coords = torch.tensor([item["box"] for item in boxes], dtype=torch.float32)
    scores = torch.tensor([item["confidence"] for item in boxes], dtype=torch.float32)
    classes = torch.tensor([VOCABULARY.index(item["label"]) for item in boxes])
    keep = batched_nms(coords, scores, classes, iou_threshold=0.5)
    return [boxes[i] for i in keep.tolist()]


class Detector:
    def __init__(self, device: str = "auto", mode: str = "single"):
        if mode not in DETECTOR_MODES:
            raise ValueError(f"Unknown detector mode: {mode}")
        self.mode = mode
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if mode == "fog" else None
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

    def _enhance(self, image):
        lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

    def _predict(self, images, size, conf):
        results = self.model.predict(images, imgsz=size, conf=conf, device=self.device, verbose=False)
        batch_detections = []
        for result in results:
            boxes_data = []
            if result.boxes is not None and len(result.boxes):
                xyxyn = result.boxes.xyxyn.cpu().numpy()
                for i, box in enumerate(result.boxes):
                    cls_id = int(box.cls[0])
                    label = self.model.names[cls_id]
                    label = STORED_AS.get(label, label)
                    confidence = round(float(box.conf[0]), 4)
                    coords = [round(float(c), 4) for c in xyxyn[i]]
                    boxes_data.append({
                        "label": label,
                        "confidence": confidence,
                        "box": coords,
                    })
            batch_detections.append(boxes_data)
        return batch_detections

    def detect_batch(self, images, conf=0.20):
        self._load()
        original = self._predict(images, 640, conf)
        if self.mode == "single":
            return original
        merged = []
        # Bound the number of full-size contrast copies and 1280 px inputs in memory.
        for start in range(0, len(images), 8):
            batch = images[start:start + 8]
            enhanced = self._predict([self._enhance(image) for image in batch], 1280, conf)
            for first, second in zip(original[start:start + len(batch)], enhanced, strict=True):
                merged.append(combine_detections(first, second))
        return merged
