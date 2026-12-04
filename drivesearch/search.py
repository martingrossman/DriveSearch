from __future__ import annotations

import time

import numpy as np

from .config import MODEL_KEY
from .detector import VOCABULARY
from .weather import weather_intent, weather_prompts, weather_scores


def query_labels(query):
    query_lower = query.lower()
    detected = []
    for word in VOCABULARY:
        if word in query_lower:
            detected.append(word)
        elif word + "s" in query_lower:
            detected.append(word)
    mapped = []
    for word in detected:
        if word in ("oncoming car", "vehicle"):
            mapped.append("car")
        elif word == "person":
            mapped.append("pedestrian")
        else:
            mapped.append(word)
    return list(dict.fromkeys(mapped))


def cosine(vectors, query):
    """Score all stored vectors against one or more prompts in Float32."""
    query = np.asarray(query, dtype=np.float32)
    norms = np.linalg.norm(query, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("The text encoder returned an invalid embedding.")
    query = query / norms

    scores = np.empty((len(vectors), *query.shape[:-1]), dtype=np.float32)
    for start in range(0, len(vectors), 8192):
        stop = start + 8192
        block = vectors[start:stop].astype(np.float32)
        block_norms = np.sqrt(np.einsum("ij,ij->i", block, block, dtype=np.float32))
        if query.ndim == 2:
            block_norms = block_norms[:, None]
        result = block @ query.T
        scores[start:stop] = np.divide(result, block_norms, out=np.zeros_like(result), where=block_norms > 0)
    return np.clip(scores, -1.0, 1.0, out=scores)


def merge(scores, timestamps, fps, cutoff):
    """Yield (start, end, best) ordinals for contiguous qualifying frames."""
    selected = np.flatnonzero(scores >= cutoff)
    if not len(selected):
        return
    first = last = peak = int(selected[0])
    max_gap = 1.75e6 / fps
    for ordinal in selected[1:].tolist():
        if ordinal != last + 1 or timestamps[ordinal] - timestamps[last] > max_gap:
            yield first, last, peak
            first = peak = ordinal
        elif scores[ordinal] > scores[peak]:
            peak = ordinal
        last = ordinal
    yield first, last, peak


def search(store, encoder, query, limit=24, minimum=None):
    started = time.perf_counter()
    if not store.rows():
        return {"results": [], "frames": 0, "encode_ms": 0, "search_ms": 0, "elapsed_ms": 0}

    weather, standalone = weather_intent(query)
    labels = query_labels(query)
    if weather:
        embedding = encoder.text_batch(weather_prompts(weather, None if standalone else query))
    else:
        embedding = encoder.text(query)
    encoded = time.perf_counter()
    candidates = []
    top = -np.inf
    segments = []
    with store.lock("assets", shared=True), store.connect() as db:
        for row in db.execute("SELECT * FROM videos WHERE model = ?", (MODEL_KEY,)):
            path = store.shards / row["shard"] / "embeddings.npy"
            vectors = np.load(path, mmap_mode="r", allow_pickle=False)
            scores = cosine(vectors, embedding)
            if weather:
                scores = weather_scores(scores, weather, standalone)
            if labels:
                matching = store.matching_ordinals(row["id"], labels, db)
                if matching is not None:
                    mask = np.zeros(len(scores), dtype=bool)
                    for o in matching:
                        if o < len(mask):
                            mask[o] = True
                    scores = np.where(mask, scores, -np.inf)
            candidates.append((row, scores))
            top = max(top, float(scores.max()))
        cutoff = top - 0.045 if minimum is None else minimum

        for row, scores in candidates:
            peak = scores.max()
            if not np.isfinite(peak) or peak < cutoff:
                continue
            stamps = store.timestamps(row["id"], db)
            for start, end, best in merge(scores, stamps, row["fps"], cutoff):
                prefix = f"/media/{row['id']}/{row['shard']}"
                segments.append({
                    "filename": row["path"], "start": stamps[start] / 1e6,
                    "end": min(row["duration"], stamps[end] / 1e6 + 1 / row["fps"]),
                    "time": stamps[best] / 1e6, "score": float(scores[best]),
                    "thumbnail": f"{prefix}/frame/{best}", "video": f"{prefix}/video",
                    "video_id": row["id"], "shard": row["shard"], "ordinal": best,
                    "boxes": store.frame_boxes(row["id"], best, db),
                })
    segments.sort(key=lambda hit: (-hit["score"], hit["filename"], hit["time"]))
    finished = time.perf_counter()
    return {
        "results": segments[:limit], "total_segments": len(segments),
        "frames": sum(len(scores) for _, scores in candidates),
        "encode_ms": round((encoded - started) * 1000, 2),
        "search_ms": round((finished - encoded) * 1000, 2),
        "elapsed_ms": round((finished - started) * 1000, 2),
    }
