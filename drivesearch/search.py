from __future__ import annotations

import re
import time

import numpy as np

from .config import MODEL_KEY

SUN_TERMS = r"sunny|sunshine|(?:clear(?: blue)?|blue) sk(?:y|ies)|(?:bright|direct) sunlight"
SUN_QUERY = re.compile(rf"\b(?:{SUN_TERMS})\b", re.IGNORECASE)
SUN_ONLY = re.compile(
    rf"(?:bright\s+|very\s+)?(?:{SUN_TERMS})(?:\s+(?:weather|day|roads?|conditions))?[.!?]?",
    re.IGNORECASE,
)
WEATHER_ALTERNATIVE = (
    r"rain(?:y|ing)?|fog(?:gy)?|cloudy|overcast|snow(?:y|ing)?|snowfall|night|"
    r"(?:clear(?: blue)?|blue) sk(?:y|ies)|sunny|sunshine"
)
SUN_REFERENCE = (
    "a dashcam image of a road on a bright sunny day with blue sky and direct sunlight",
    "a road on a sunny day, brightly lit by the sun with distinct shadows",
    "clear blue sky above a road in bright midday sunshine",
)
OTHER_WEATHER = (
    "a dashcam image of a road in rainy weather with falling rain",
    "a dashcam image of a road in dense fog and reduced visibility",
    "a dashcam image of a road under a gray overcast sky without direct sunlight",
    "a dashcam image of a road at night under a dark sky",
    "a dashcam image of a road during heavy snowfall",
    "a snow-covered road on a gray winter day without direct sunlight",
    "a road at twilight with cold blue light, before sunrise or after sunset",
)
MIN_SUN_SIMILARITY = 0.10
MIN_SUN_MARGIN = 0.015


def wants_sunshine(query):
    match = SUN_QUERY.search(query)
    if not match:
        return False
    before, after = query[:match.start()], query[match.end():]
    return not (
        re.search(r"\b(?:not|no|without|non)[\s-]+(?:very\s+|a\s+)?$", before, re.I)
        or re.search(rf"\b(?:{WEATHER_ALTERNATIVE})\s+or\s+$", before, re.I)
        or re.match(rf"\s+or\s+(?:{WEATHER_ALTERNATIVE})\b", after, re.I)
    )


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


def sunny_scores(vectors, prompts, sunny_only):
    scores = cosine(vectors, prompts)
    end = len(SUN_REFERENCE)
    sun = scores[:, :end].max(axis=1)
    other_weather = scores[:, end:end + len(OTHER_WEATHER)].max(axis=1)
    # Require positive visual evidence as well as a lead over the alternatives.
    # This rejects blank or transitional frames that score poorly on every prompt.
    eligible = (sun >= MIN_SUN_SIMILARITY) & (sun - other_weather >= MIN_SUN_MARGIN)
    rank = sun if sunny_only else scores[:, -1]
    return np.where(eligible, rank, -np.inf)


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

    sunny = wants_sunshine(query)
    sunny_only = sunny and SUN_ONLY.fullmatch(query.strip()) is not None
    if sunny:
        prompts = SUN_REFERENCE + OTHER_WEATHER
        if not sunny_only:
            prompts += (query,)
        embedding = encoder.text_batch(prompts)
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
            scores = sunny_scores(vectors, embedding, sunny_only) if sunny else cosine(vectors, embedding)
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
