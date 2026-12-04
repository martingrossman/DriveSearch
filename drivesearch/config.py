from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DRIVESEARCH_DATA", ROOT / "data")).expanduser().resolve()
VIDEOS = DATA / "videos"
MODEL_DIR = DATA / "model"
INDEX = DATA / "index"
MODEL = "google/siglip2-base-patch16-224"
REVISION = "75de2d5"
MODEL_KEY = f"{MODEL}@{REVISION}"
MODEL_FILES = ("config.json", "model.safetensors", "preprocessor_config.json",
               "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json")
STATIC = ROOT / "drivesearch" / "static"
SOURCES = ROOT / "scripts" / "video_sources.json"
DEFAULT_FPS = 1.0
MIN_FPS = 0.1
MAX_FPS = 60.0
DIM = 768
