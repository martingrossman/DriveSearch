"""Review extra car and truck proposals independently of the accepted detections."""
from bisect import bisect_left
from collections import defaultdict
from io import BytesIO

from PIL import Image

from .detector import VEHICLES
from .encounters import associations, lamp_box_cost, overlap

VERSION = 1
LOW, HIGH = .12, .20
LABELS = {"car", "truck"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS weak_vehicle_runs (
    video_id INTEGER PRIMARY KEY REFERENCES object_track_runs(video_id) ON DELETE CASCADE,
    shard TEXT NOT NULL, version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS weak_vehicle_boxes (
    video_id INTEGER NOT NULL REFERENCES weak_vehicle_runs(video_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL,
    x1 REAL NOT NULL,y1 REAL NOT NULL,x2 REAL NOT NULL,y2 REAL NOT NULL,support TEXT NOT NULL,
    PRIMARY KEY (video_id,ordinal,label,x1,y1,x2,y2),
    FOREIGN KEY (video_id,ordinal) REFERENCES frames(video_id,ordinal) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE VIEW IF NOT EXISTS review_weak_predictions AS
 SELECT d.*,v.path,v.size,v.modified,v.shard,f.timestamp_us,
 COALESCE(a.status,'pending') AS status,a.corrected_label,COALESCE(a.revision,0) AS revision
 FROM weak_vehicle_boxes d JOIN videos v ON v.id=d.video_id JOIN frames f USING(video_id,ordinal)
 LEFT JOIN review_decisions a ON a.path=v.path AND a.size=v.size AND a.modified=v.modified
 AND a.timestamp_us=f.timestamp_us AND a.predicted_label=d.label AND a.x1=d.x1 AND a.y1=d.y1
 AND a.x2=d.x2 AND a.y2=d.y2;
CREATE VIEW IF NOT EXISTS review_box_status AS
 SELECT label,status,corrected_label FROM review_predictions
 UNION ALL SELECT label,status,corrected_label FROM review_weak_predictions;
"""


def nearby_cost(a, b):
    iou = overlap(a["box"], b["box"])
    if a["label"] == b["label"] and iou >= .40:
        return 1 - iou
    return None


def supported_boxes(proposals, strong, stamps, pairs, fps):
    candidates = []
    for i, hits in enumerate(proposals):
        occupied = [hit["box"] for hit in strong[i]]
        new = []
        for hit in sorted(hits, key=lambda h: -h["confidence"]):
            if (hit["label"] in LABELS and LOW <= hit["confidence"] < HIGH
                    and all(overlap(hit["box"], box) < .40 for box in occupied)):
                new.append(hit)
                occupied.append(hit["box"])
        candidates.append(new)

    lamps = defaultdict(list)
    for start, end, kind, *coords in pairs:
        for i in range(bisect_left(stamps, start), bisect_left(stamps, end)):
            lamps[i].append((kind, coords))
    for i, hits in enumerate(candidates):
        support = [set() for _ in hits]
        for j in (i-1, i+1):
            if not (0 <= j < len(stamps) and 0 < abs(stamps[j]-stamps[i]) <= min(750_000, 1_500_000/fps)):
                continue
            for other, reason in ((strong[j], "adjacent detection"), (candidates[j], "adjacent candidate")):
                for a, _ in associations(hits, other, nearby_cost):
                    support[a].add(reason)
        # A lamp already explained by a regular vehicle is unavailable to a new proposal.
        available = [(kind, p) for kind, p in lamps[i]
                     if all(lamp_box_cost(p, h["box"]) is None for h in strong[i])]
        for a, b in associations(hits, available, lambda hit, lamp: lamp_box_cost(lamp[1], hit["box"])):
            support[a].add(available[b][0] + " pair")
        for hit, reasons in zip(hits, support, strict=True):
            yield i, hit["label"], hit["confidence"], *hit["box"], ", ".join(sorted(reasons))


def update_recording(store, row, detector, batch_size, update):
    video, shard = row["id"], row["shard"]
    with store.connect() as db:
        if db.execute("SELECT 1 FROM weak_vehicle_runs WHERE video_id=? AND shard=? AND version=?",
                      (video, shard, VERSION)).fetchone():
            return False
        stamps = store.timestamps(video, db)
        strong = [[] for _ in stamps]
        for ordinal, label, *coords in db.execute(
                "SELECT ordinal,label,x1,y1,x2,y2 FROM detections WHERE video_id=?", (video,)):
            if label in VEHICLES:
                strong[ordinal].append(dict(label=label, box=coords))
        pairs = db.execute("SELECT start_us,end_us,kind,lx,ly,rx,ry FROM vehicle_lamps WHERE shard=?", (shard,)).fetchall()
    proposals = []
    batch_size = min(4, batch_size)
    detector._load()
    for start in range(0, len(stamps), batch_size):
        stop = min(start+batch_size, len(stamps))
        with store.connect() as db:
            rows = db.execute("SELECT ordinal,jpeg FROM review_images WHERE video_id=? AND ordinal>=? AND ordinal<? "
                              "ORDER BY ordinal", (video, start, stop)).fetchall()
        if [r[0] for r in rows] != list(range(start, stop)):
            raise ValueError("Missing camera sample during vehicle candidate review.")
        images = [detector._enhance(Image.open(BytesIO(r[1])).convert("RGB")) for r in rows]
        proposals.extend(detector._predict(images, 1280, LOW))
        update(stop, len(stamps))
    with store.lock("assets"), store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM object_track_runs WHERE video_id=? AND shard=?", (video, shard)).fetchone() or not store.source(row):
            raise RuntimeError("The camera recording changed during candidate review.")
        db.execute("DELETE FROM weak_vehicle_runs WHERE video_id=?", (video,))
        db.execute("INSERT INTO weak_vehicle_runs VALUES (?,?,?)", (video, shard, VERSION))
        db.executemany("INSERT INTO weak_vehicle_boxes VALUES (?,?,?,?,?,?,?,?,?)",
                       ((video, *hit) for hit in supported_boxes(proposals, strong, stamps, pairs, row["fps"])))
    return True
