"""Model evidence and original camera JPEGs for the Parquet review collection."""
from __future__ import annotations

import json

import numpy as np

from . import annotations
from .camera_parquet import sampled_jpegs
from .config import COMPARISON_REPORT
from .detector import LABELS
from .object_tracks import LABELS as TRACK_LABELS

SCHEMA = """
CREATE TABLE IF NOT EXISTS review_verification (
    video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
    shard TEXT NOT NULL, version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS review_box_evidence (
    video_id INTEGER NOT NULL, ordinal INTEGER NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    decision TEXT NOT NULL, rival TEXT, cosine_margin REAL,
    FOREIGN KEY (video_id, ordinal) REFERENCES frames(video_id, ordinal) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_review_box_evidence ON review_box_evidence(video_id, ordinal);
CREATE VIEW IF NOT EXISTS review_predictions AS
 SELECT d.*, v.path, v.size, v.modified, v.shard, f.timestamp_us,
        COALESCE(a.status,'pending') AS status, a.corrected_label, COALESCE(a.revision,0) AS revision
 FROM detections d JOIN videos v ON v.id=d.video_id JOIN frames f USING(video_id,ordinal)
 LEFT JOIN review_decisions a ON a.path=v.path AND a.size=v.size AND a.modified=v.modified
   AND a.timestamp_us=f.timestamp_us AND a.predicted_label=d.label
   AND a.x1=d.x1 AND a.y1=d.y1 AND a.x2=d.x2 AND a.y2=d.y2;
"""




def options(store):
    with store.connect() as db:
        counts = db.execute("SELECT (SELECT COUNT(*) FROM detections), COUNT(*) FROM review_box_status WHERE status!='pending'").fetchone()
        return {
            "recordings": [dict(row) for row in db.execute("SELECT id, path, frame_count FROM videos ORDER BY path")],
            "objects": [row[0] for row in db.execute("SELECT DISTINCT label FROM detections ORDER BY label")],
            "track_labels": sorted(TRACK_LABELS),
            "prompts": {}, "annotation_history": True,
            "comparison_available": (store.videos.parent / COMPARISON_REPORT).is_file(),
            "scene_comparison_available": (store.videos.parent / "experiments" / "scene-comparison.html").is_file(),
            "boxes": counts[0], "reviewed": counts[1],
            "classes": sorted(set(LABELS) | {r[0] for r in db.execute(
                "SELECT DISTINCT corrected_label FROM review_decisions WHERE corrected_label IS NOT NULL")}),
            "progress": store.read_progress(),
        }


def review_boxes(db, video_id, ordinal, weak=False):
    table = "review_weak_predictions" if weak else "review_predictions"
    rows = db.execute(f"""SELECT * FROM {table} WHERE video_id=? AND ordinal=?
                          ORDER BY confidence DESC,label,x1,y1,x2,y2""", (video_id, ordinal))
    return [dict(label=r["label"], confidence=r["confidence"], box=[r[k] for k in ("x1","y1","x2","y2")],
                 **({"support":r["support"]} if weak else {}),
                 status=r["status"], corrected_label=r["corrected_label"], revision=r["revision"]) for r in rows]


def save_decision(store, video, shard, ordinal, change):
    from fastapi import HTTPException

    corrected = change.corrected_label
    if corrected is not None:
        corrected = " ".join(corrected.split()).lower()
    if change.status == "relabeled":
        if not corrected or corrected == change.label or not corrected.isprintable():
            raise HTTPException(422, "Choose a different class, or use Correct.")
    elif corrected is not None:
        raise HTTPException(422, "A replacement class is only used for a relabel.")
    with store.connect() as db:
        annotations.attach(db, store.annotations)
        db.execute("BEGIN IMMEDIATE")
        for table in ("review_predictions", "review_weak_predictions"):
            row = db.execute(f"""SELECT * FROM {table} WHERE video_id=? AND shard=? AND ordinal=?
                                AND label=? AND x1=? AND y1=? AND x2=? AND y2=?""",
                             (video, shard, ordinal, change.label, *change.box)).fetchone()
            if row is not None:
                break
        if row is None:
            raise HTTPException(409, "This prediction changed during indexing. Reopen the frame.")
        return annotations.record(db, row, change, corrected)


def gallery(store, model, label, video_id, confidence, offset, limit, status="any", *,
            track_source="all", track_id=None, track_run=None, support="supported"):
    fields = "v.id AS video_id, v.path, v.shard, f.ordinal, f.timestamp_us"
    source = " FROM frames f JOIN videos v ON v.id=f.video_id"
    conditions = []
    terms = []
    if video_id is not None:
        conditions.append("v.id=?")
        terms.append(video_id)
    order = "v.path, f.ordinal"
    if model in ("yolo", "candidates"):
        table = "review_predictions" if model == "yolo" else "review_weak_predictions"
        predicate = "d.video_id=v.id AND d.ordinal=f.ordinal AND d.confidence>=?"
        terms.append(confidence)
        if model == "candidates" and support != "all":
            predicate += " AND d.support!=''" if support == "supported" else " AND d.support=''"
        if label:
            predicate += " AND d.label=?"
            terms.append(label)
        if status != "any":
            predicate += " AND d.status=?"
            terms.append(status)
        conditions.append(f"EXISTS (SELECT 1 FROM {table} d WHERE {predicate})")
    elif model == "tracks":
        track_filters = []
        track_terms = []
        if label:
            track_filters.append("t.label=?")
            track_terms.append(label)
        if track_source != "all":
            track_filters.append("t.estimated=?")
            track_terms.append(int(track_source == "estimated"))
        if track_id is not None:
            track_filters.append("t.track=?")
            track_terms.append(track_id)
        track_where = "".join(" AND " + clause for clause in track_filters)
        conditions.append("EXISTS (SELECT 1 FROM object_track_samples t WHERE t.video_id=v.id AND t.ordinal=f.ordinal"
                          + track_where + ")")
        terms.extend(track_terms)
    elif model == "lamps":
        predicate = "p.shard=v.shard AND p.start_us BETWEEN f.timestamp_us-99999 AND f.timestamp_us AND p.end_us>f.timestamp_us"
        if label:
            predicate += " AND p.kind=?"
            terms.append(label)
        conditions.append(f"EXISTS (SELECT 1 FROM vehicle_lamps p WHERE {predicate})")
    if conditions:
        source += " WHERE " + " AND ".join(conditions)
    items = []
    with store.connect() as db:
        db.execute("BEGIN")
        if model == "tracks" and track_id is not None:
            if not db.execute("SELECT 1 FROM object_track_runs WHERE video_id=? AND run=?", (video_id, track_run)).fetchone():
                from fastapi import HTTPException
                raise HTTPException(409, "This recording’s tracks have been rebuilt. Open Object tracks to select it again.")
        total = db.execute("SELECT count(*)" + source, terms).fetchone()[0]
        rows = db.execute("SELECT " + fields + source + " ORDER BY " + order + " LIMIT ? OFFSET ?", (*terms, limit, offset))
        for row in rows:
            frame = dict(row)
            video, ordinal, stamp, shard = frame["video_id"], frame["ordinal"], frame["timestamp_us"], frame["shard"]
            frame["boxes"] = review_boxes(db, video, ordinal, weak=model == "candidates")
            if model == "candidates":
                frame["boxes"] = [b for b in frame["boxes"] if (not label or b["label"] == label)
                                  and b["confidence"] >= confidence and (status == "any" or b["status"] == status)
                                  and (support == "all" or bool(b["support"]) == (support == "supported"))]
            if model == "tracks":
                samples = db.execute("SELECT t.*,r.run FROM object_track_samples t JOIN object_track_runs r USING(video_id) "
                                     "WHERE t.video_id=? AND t.ordinal=?" + track_where + " ORDER BY t.track",
                                     (video, ordinal, *track_terms))
                frame["tracks"] = [dict(id=r["track"], run=r["run"], label=r["label"], estimated=bool(r["estimated"]),
                                        box=[r[k] for k in ("x1","y1","x2","y2")]) for r in samples]
            frame["lights"] = store.headlight_window(video, shard, stamp, stamp+1, db, "all")
            frame["scores"] = []
            base = f"/media/{video}/{shard}"
            frame.update(thumbnail=f"{base}/frame/{ordinal}", picture=f"{base}/picture/{ordinal}", video=f"{base}/video")
            items.append(frame)
    return {"total": total, "items": items}
