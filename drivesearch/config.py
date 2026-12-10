from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DRIVESEARCH_DATA", ROOT / "data")).expanduser().resolve()
VIDEOS = DATA / "videos"
MODEL_DIR = DATA / "model"
COMPARISON_REPORT = Path("experiments") / "detector-comparison.html"
SCENE_COMPARISON_REPORT = Path("experiments") / "scene-comparison.html"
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


def selected_source(data=DATA):
    setting = data / "source.json"
    if not setting.is_file():
        return None
    config = json.loads(setting.read_text(encoding="utf-8"))
    if config.get("collection") == "prq":
        return data / "prq"
    relative = config["file"]
    path = (data / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(data):
        raise ValueError(f"Invalid source path in {setting}.")
    return path


def select_source(path, data=DATA):
    setting = data / "source.json"
    if path is None:
        setting.unlink(missing_ok=True)
        return
    path = Path(path).expanduser().resolve()
    collection = path == data / "prq" and path.is_dir()
    if not collection and (not path.is_file() or not path.is_relative_to(data)):
        raise ValueError(f"Select an existing file inside {data}.")
    with tempfile.NamedTemporaryFile(mode="w", dir=data, delete=False, encoding="utf-8") as file:
        json.dump({"collection": "prq"} if collection else {"file": path.relative_to(data).as_posix()}, file)
        temporary = Path(file.name)
    try:
        temporary.replace(setting)
    finally:
        temporary.unlink(missing_ok=True)
