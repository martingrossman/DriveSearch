from __future__ import annotations

from threading import Lock

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoProcessor

from .config import MODEL_DIR


class Encoder:
    def __init__(self, device="auto", model_dir=MODEL_DIR):
        self.model_dir = model_dir
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device

        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch cannot access Apple MPS. Check that Python is running natively on arm64.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access NVIDIA CUDA.")
        self.lock = Lock()
        self.model = None

    def _load(self):
        if self.model is not None:
            return

        if not (self.model_dir / "model.safetensors").is_file():
            raise RuntimeError("The local SigLIP 2 model is missing. Run setup first.")

        processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True, use_fast=True)
        model = AutoModel.from_pretrained(
            self.model_dir, local_files_only=True, use_safetensors=True,
            dtype=torch.float16 if self.device in {"mps", "cuda"} else torch.float32,
            attn_implementation="eager",
        ).eval().to(self.device)
        self.processor = processor
        self.model = model

    def warmup(self):
        with self.lock:
            self._load()

    @staticmethod
    def _packed(features):
        # Transformers 4.x returns the projected vectors directly.
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return normalize(features.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def images(self, images):
        with self.lock:
            self._load()
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.model.dtype)
            return self._packed(self.model.get_image_features(**inputs))

    def text(self, query):
        return self.text_batch([query])[0]

    @torch.inference_mode()
    def text_batch(self, queries):
        with self.lock:
            self._load()
            inputs = self.processor(
                text=list(queries), padding="max_length", max_length=64, truncation=True, return_tensors="pt",
            )
            return self._packed(self.model.get_text_features(**inputs.to(self.device)))
