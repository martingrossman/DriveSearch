from __future__ import annotations

import logging
import math
import shutil
import time
from uuid import uuid4

import numpy as np

from .config import DIM, MAX_FPS, MIN_FPS, MODEL_KEY
from .detector import DETECTOR_MODES, Detector
from .headlights import tracked_pairs
from .media import EXTENSIONS, frames, make_proxy, probe

log = logging.getLogger(__name__)


def validate_fps(fps):
    if not math.isfinite(fps) or not MIN_FPS <= fps <= MAX_FPS:
        raise ValueError(f"Sampling rate must be between {MIN_FPS:g} and {MAX_FPS:g} FPS.")


def discover(store):
    if store.single_file is not None:
        path = store.single_file
        if not path.is_file() or path.resolve() != path or not path.is_relative_to(store.videos):
            raise ValueError(f"The selected source is missing or moved: {path}")
        return {path.relative_to(store.videos).as_posix(): path}
    paths = {}
    for path in store.videos.rglob("*"):
        relative = path.relative_to(store.videos)
        if path.suffix.lower() not in EXTENSIONS or any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(store.videos):
            paths[relative.as_posix()] = path
    return dict(sorted(paths.items()))


def index_video(store, encoder, path, key, fps, batch_size, signature, update, detector=None, previous_shard=None):
    shard = uuid4().hex
    target = store.shards / shard
    target.mkdir()
    try:
        media = probe(path)
        timestamps = []
        batches = []
        images = []
        detections = []
        thumbnail_size = 0
        start_ordinal = 0
        mode = detector.mode if detector else "single"
        for stamp, image in frames(path, media, fps, max_video_side=1280 if mode == "fog" else 384):
            thumb = target / f"{len(timestamps)}.jpg"
            preview = image
            if max(image.size) > 384:
                preview = image.copy()
                preview.thumbnail((384, 384))
            preview.save(thumb, "JPEG", quality=78)
            thumbnail_size += thumb.stat().st_size
            timestamps.append(stamp)
            images.append(image)
            if len(images) == batch_size:
                batches.append(encoder.images(images))
                if detector:
                    batch_det = detector.detect_batch(images)
                    for offset, boxes_list in enumerate(batch_det):
                        ord_idx = start_ordinal + offset
                        for item in boxes_list:
                            detections.append((ord_idx, item["label"], item["confidence"], *item["box"]))
                start_ordinal = len(timestamps)
                images.clear()
                update(len(timestamps), stamp / 1e6, media.duration, "Embedding frames")
        if images:
            batches.append(encoder.images(images))
            if detector:
                batch_det = detector.detect_batch(images)
                for offset, boxes_list in enumerate(batch_det):
                    ord_idx = start_ordinal + offset
                    for item in boxes_list:
                        detections.append((ord_idx, item["label"], item["confidence"], *item["box"]))
        if not timestamps:
            raise ValueError("No timestamped video frames could be decoded.")

        vectors = np.concatenate(batches).astype(np.float16)
        if vectors.shape != (len(timestamps), DIM) or not np.isfinite(vectors).all():
            raise ValueError("The encoder returned invalid embeddings.")
        embedding = target / "embeddings.npy"
        np.save(embedding, vectors, allow_pickle=False)
        (target / "detector-mode").write_text(mode, encoding="utf-8")

        proxy_bytes = 0
        if not media.direct:
            proxy = target / "playback.mp4"
            if previous_shard and (store.shards / previous_shard / "playback.mp4").is_file():
                update(len(timestamps), media.duration, media.duration, "Reusing browser playback copy")
                shutil.copy2(store.shards / previous_shard / "playback.mp4", proxy)
            else:
                update(len(timestamps), media.duration, media.duration, "Preparing browser playback")
                make_proxy(path, media, proxy)
            proxy_bytes = proxy.stat().st_size

        headlights = None
        if mode == "fog":
            update(len(timestamps), media.duration, media.duration, "Tracking headlights and taillights")
            headlights = list(tracked_pairs(path, media))
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != signature:
            raise RuntimeError("The video changed during indexing. Run indexing again.")
        store.publish({
            "path": key, "size": current.st_size, "modified": current.st_mtime_ns, "fps": fps,
            "model": MODEL_KEY, "duration": max(media.duration, timestamps[-1] / 1e6),
            "shard": shard, "frame_count": len(timestamps), "vector_bytes": embedding.stat().st_size,
            "thumbnail_bytes": thumbnail_size, "proxy_bytes": proxy_bytes,
        }, timestamps, detections, headlights)
        return len(timestamps)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def index_library(store, encoder, fps, batch_size, force=False, announce=None, detector=None, detector_mode=None):
    validate_fps(fps)
    with store.lock("index", blocking=False):
        if detector_mode is None:
            detector_mode = detector.mode if detector else store.read_progress().get("detector_mode", "single")
        if detector_mode not in DETECTOR_MODES or (detector and detector.mode != detector_mode):
            raise ValueError(f"Invalid detector mode: {detector_mode}")
        if detector is None:
            detector = Detector(encoder.device, mode=detector_mode)
        started = time.perf_counter()
        progress = {"state": "running", "fps": fps, "device": encoder.device, "detector_mode": detector_mode, "total": 0,
                    "done": 0, "indexed": 0, "skipped": 0, "removed": 0, "headlights_updated": 0,
                    "frames": 0, "file": None, "file_frames": 0, "file_fraction": 0,
                    "stage": "Scanning videos", "errors": []}

        def emit(**fields):
            progress.update(**fields, seconds=round(time.perf_counter() - started, 3))
            store.save_progress(progress)
            if announce:
                announce(progress)

        emit()
        try:
            paths = discover(store)
            known = store.rows()
            removed = [r for key, r in known.items() if key not in paths]
            store.prune(removed)
            emit(total=len(paths), removed=len(removed))

            for key, path in paths.items():
                previous = known.get(key)
                stat = path.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                same_source = previous and (previous["size"], previous["modified"]) == signature
                unchanged = same_source and (previous["fps"], previous["model"]) == (fps, MODEL_KEY)
                if unchanged and not force:
                    folder = store.shards / previous["shard"]
                    marker = folder / "detector-mode"
                    previous_mode = marker.read_text(encoding="utf-8") if marker.exists() else "single"
                    if previous_mode == detector_mode and (folder / "embeddings.npy").is_file():
                        if detector_mode == "fog" and not store.headlights_indexed(previous["shard"]):
                            emit(file=key, stage="Tracking headlights and taillights")
                            try:
                                pairs = list(tracked_pairs(path, probe(path)))
                                with store.lock("assets"), store.connect() as db:
                                    if not store.source(previous):
                                        raise RuntimeError("The camera source changed during lamp tracking.")
                                    store.save_headlights(db, previous["id"], previous["shard"], pairs)
                            except Exception as exc:
                                progress["errors"].append({"file": key, "message": str(exc)})
                            else:
                                progress["headlights_updated"] += 1
                        else:
                            progress["skipped"] += 1
                        emit(done=progress["done"] + 1, file=None)
                        continue

                def update(count, timestamp, duration, stage):
                    emit(file_frames=count, file_fraction=min(1, timestamp / duration) if duration else 0,
                         stage=stage)

                emit(file=key, file_frames=0, file_fraction=0, stage="Decoding video")
                try:
                    count = index_video(
                        store, encoder, path, key, fps, batch_size, signature, update,
                        detector=detector, previous_shard=previous["shard"] if same_source else None,
                    )
                except Exception as exc:
                    log.warning("Could not index %s: %s", key, exc)
                    progress["errors"].append({"file": key, "message": str(exc)})
                else:
                    progress["indexed"] += 1
                    progress["frames"] += count
                emit(done=progress["done"] + 1, file=None, file_fraction=0, stage="Scanning videos")
            emit(state="finished" if not progress["errors"] else "failed", stage="Indexing complete")
        except BaseException as exc:
            progress["errors"].append({"file": None, "message": str(exc) or type(exc).__name__})
            emit(state="failed", stage="Indexing stopped")
            raise
        return progress
