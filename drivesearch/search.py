from __future__ import annotations

import re
import time
from itertools import groupby

import numpy as np

from .config import MODEL_KEY
from .detector import LABELS, STORED_AS
from .encounters import BODY, HEAD, TAIL
from .weather import RULES, weather_intent, weather_prompts, weather_scores


# Query words for classes the detector saves under another label, such as person -> pedestrian.
LABEL_ALIASES = {**STORED_AS, "people": "pedestrian", "persons": "pedestrian", "vehicles": "car"}


def query_labels(query):
    """Return detector labels named in the query, in vocabulary order.

    Longer labels claim their words first, so "police car" does not also require a plain "car" box.
    """
    remaining = query
    found = set()
    terms = LABELS + list(LABEL_ALIASES)
    for term in sorted(terms, key=len, reverse=True):
        pattern = rf"\b{re.escape(term)}(?:s|es)?\b"
        if re.search(pattern, remaining, re.I):
            found.add(LABEL_ALIASES.get(term, term))
            remaining = re.sub(pattern, " ", remaining, flags=re.I)
    return [word for word in LABELS if word in found]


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


def evidence_groups(store, row, labels, headlights, likely, db, light_kind="headlight"):
    direct = store.matching_ordinals(row["id"], labels, db)
    if labels and (headlights or "car" in labels):
        direct = direct or set()
    if not (headlights or likely):
        return [("objects", direct)]
    tracked = store.headlight_ordinals(row, db, light_kind)
    if headlights:
        name = "vehicle_lights" if light_kind == "all" else light_kind + "s"
        primary = (name, tracked if direct is None else tracked & direct)
    else:
        primary = ("objects", direct)
    if not likely:
        return [primary]
    required = [label for label in labels if label != "car"]
    extra = tracked - direct
    if required:
        extra &= store.matching_ordinals(row["id"], required, db) or set()
    return [primary, ("likely_vehicle", extra)]


def encounter_ranges(members, scores, cutoff, required_lamps):
    """Keep distinct vehicles separate even when their timestamp ranges overlap."""
    for track, samples in groupby(members, key=lambda member: member[0]):
        def eligible(member):
            _, ordinal, flags = member
            return (flags & required_lamps) == required_lamps and scores[ordinal] >= cutoff

        for qualifies, run in groupby(samples, key=eligible):
            if not qualifies:
                continue
            _, first, sources = next(run)
            best = last = first
            for _, last, flags in run:
                sources |= flags
                if scores[last] > scores[best]:
                    best = last
            kind = "likely_vehicle" if not sources & BODY else "vehicle_encounter" if sources != BODY else "objects"
            yield first, last, best, kind, track, sources


def search(store, encoder, query, limit=24, minimum=None, include_likely=False, *,
           mode="filtered", weather_minimum=None, weather_margin=None):
    started = time.perf_counter()
    weather, standalone = weather_intent(query)
    rule = RULES.get(weather)
    weather_defaults = {"condition": weather, "minimum": rule.minimum, "margin": rule.margin} if rule else None
    use_weather = bool(weather and mode != "direct")
    manual = any(value is not None for value in (minimum, weather_minimum, weather_margin))
    allow_fallback = use_weather and mode == "auto" and not manual
    ranking = "weather" if use_weather else "direct"
    if not store.rows():
        return {"results": [], "frames": 0, "encode_ms": 0, "search_ms": 0, "elapsed_ms": 0,
                "ranking": ranking, "weather_defaults": weather_defaults}

    labels = query_labels(query)
    headlights = bool(re.search(r"\bhead[ -]?(?:light|lamp)s?\b", query, re.I))
    taillights = bool(re.search(r"\b(?:tail[ -]?(?:light|lamp)|rear[ -]light)s?\b", query, re.I))
    lamps = headlights or taillights
    requested_flags = (HEAD if headlights else 0) | (TAIL if taillights else 0)
    likely = include_likely and "car" in labels
    light_kind = "all" if (likely and not lamps) or (headlights and taillights) else "taillight" if taillights else "headlight"
    # An explicit evidence-only request lists every eligible segment, sorted by cosine.
    simple = re.fullmatch(r"\s*(?:(?:oncoming\s+)?head[ -]?(?:light|lamp)s?|tail[ -]?(?:light|lamp)s?|rear lights?|cars?)\s*[.!?]?\s*", query, re.I)
    # The tokenizer is case-sensitive. Weather chips and typed terms should
    # produce the same direct ranking, including on an automatic fallback.
    text_query = query.strip().rstrip(".!?").strip().casefold() if standalone else query
    if use_weather:
        embedding = encoder.text_batch(weather_prompts(weather, text_query if allow_fallback or not standalone else None))
    else:
        embedding = encoder.text(text_query)
    encoded = time.perf_counter()
    candidates = []
    direct_candidates = []
    frames_scanned = 0
    segments = []
    with store.lock("assets", shared=True), store.connect() as db:
        has_tracks = None
        if lamps or likely:
            run_table = "vehicle_light_runs" if taillights else "headlight_runs"
            has_tracks = db.execute(f"""
                SELECT 1 FROM {run_table} h JOIN videos v ON v.shard = h.shard
                WHERE v.model = ? LIMIT 1
            """, (MODEL_KEY,)).fetchone() is not None
        for row in db.execute("SELECT * FROM videos WHERE model = ?", (MODEL_KEY,)):
            path = store.shards / row["shard"] / "embeddings.npy"
            vectors = np.load(path, mmap_mode="r", allow_pickle=False)
            scores = cosine(vectors, embedding)
            direct = scores[:, -1].copy() if allow_fallback else None
            if use_weather:
                # Standalone weather scores expect only reference columns.
                references = scores[:, :-1] if standalone and allow_fallback else scores
                scores = weather_scores(references, weather, standalone, weather_minimum, weather_margin)
            members = None
            if likely and db.execute("SELECT 1 FROM vehicle_light_runs WHERE shard = ?", (row["shard"],)).fetchone():
                members = db.execute("""
                    SELECT track, ordinal, evidence FROM vehicle_encounters WHERE shard = ? ORDER BY track, ordinal
                """, (row["shard"],)).fetchall()
                matching = {o for _, o, bits in members if bits & requested_flags == requested_flags}
                other = [label for label in labels if label != "car"]
                if other:
                    matching &= store.matching_ordinals(row["id"], other, db) or set()
                groups = [("encounters", matching)]
            else:
                groups = evidence_groups(store, row, labels, lamps, likely, db, light_kind)
                if headlights and taillights:
                    both = store.headlight_ordinals(row, db) & store.headlight_ordinals(row, db, "taillight")
                    groups = [(kind, matching & both) for kind, matching in groups]
            for kind, matching in groups:
                eligible = scores
                related = direct
                if matching is not None:
                    if not matching:
                        continue
                    mask = np.zeros(len(scores), dtype=bool)
                    mask[list(matching)] = True
                    eligible = np.where(mask, scores, -np.inf)
                    if direct is not None:
                        related = np.where(mask, direct, -np.inf)
                candidates.append((row, eligible, kind, members))
                if related is not None:
                    direct_candidates.append((row, related, kind, members))
            frames_scanned += len(scores)

        if direct_candidates and not any(np.isfinite(scores.max()) for _, scores, _, _ in candidates):
            ranking = "fallback"
            candidates = direct_candidates

        tops = {}
        for _, scores, kind, _ in candidates:
            tops[kind] = max(tops.get(kind, -np.inf), float(scores.max()))
        for row, scores, kind, members in candidates:
            cutoff = minimum if minimum is not None else tops[kind] - .045
            if minimum is None and simple and kind != "objects":
                cutoff = -1.
            peak = scores.max()
            if not np.isfinite(peak) or peak < cutoff:
                continue
            stamps = store.timestamps(row["id"], db)
            if members is not None:
                ranges = encounter_ranges(members, scores, cutoff, requested_flags)
            else:
                ranges = ((*part, kind, None, 0) for part in merge(scores, stamps, row["fps"], cutoff))
            for start, end, best, evidence, track, flags in ranges:
                prefix = f"/media/{row['id']}/{row['shard']}"
                segments.append({
                    "filename": row["path"], "start": stamps[start] / 1e6,
                    "end": min(row["duration"], stamps[end] / 1e6 + 1 / row["fps"]),
                    "time": stamps[best] / 1e6, "score": float(scores[best]),
                    "thumbnail": f"{prefix}/frame/{best}", "video": f"{prefix}/video",
                    "video_id": row["id"], "shard": row["shard"], "ordinal": best,
                    "boxes": store.frame_boxes(row["id"], best, db),
                    "evidence": evidence, "encounter_id": track,
                    "encounter_sources": [label for flag, label in ((BODY, "car"), (HEAD, "headlight"), (TAIL, "taillight"))
                                          if flags & flag],
                    "show_headlights": bool(lamps or likely), "light_kind": light_kind,
                    "headlights": (store.headlight_window(row["id"], row["shard"], stamps[best], stamps[best]+1, db, light_kind)
                                   if lamps or likely else []),
                })
    segments.sort(key=lambda hit: (-hit["score"], hit["filename"], hit["time"]))
    finished = time.perf_counter()
    return {
        "results": segments[:limit], "total_segments": len(segments),
        "frames": frames_scanned, "headlights_indexed": has_tracks,
        "ranking": ranking, "weather_defaults": weather_defaults,
        "encode_ms": round((encoded - started) * 1000, 2),
        "search_ms": round((finished - encoded) * 1000, 2),
        "elapsed_ms": round((finished - started) * 1000, 2),
    }
