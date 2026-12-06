"""Recording-local tracks built from accepted detector boxes at capture timestamps."""
from collections import defaultdict
from dataclasses import dataclass, field
from uuid import uuid4

from .detector import VEHICLES
from .encounters import overlap

LABELS = VEHICLES | {"pedestrian", "bicycle"}
VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS object_track_runs (
    video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
    shard TEXT NOT NULL, version INTEGER NOT NULL, run TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS object_track_samples (
    video_id INTEGER NOT NULL REFERENCES object_track_runs(video_id) ON DELETE CASCADE,
    track INTEGER NOT NULL, ordinal INTEGER NOT NULL, label TEXT NOT NULL,
    estimated INTEGER NOT NULL CHECK(estimated IN (0,1)),
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    PRIMARY KEY (video_id,track,ordinal),
    FOREIGN KEY (video_id,ordinal) REFERENCES frames(video_id,ordinal) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_track_sample ON object_track_samples(video_id,ordinal,label,estimated);
CREATE TRIGGER IF NOT EXISTS invalidate_tracks_insert AFTER INSERT ON detections
    BEGIN DELETE FROM object_track_runs WHERE video_id=NEW.video_id; END;
CREATE TRIGGER IF NOT EXISTS invalidate_tracks_delete AFTER DELETE ON detections
    BEGIN DELETE FROM object_track_runs WHERE video_id=OLD.video_id; END;
CREATE TRIGGER IF NOT EXISTS invalidate_tracks_update AFTER UPDATE ON detections
    BEGIN DELETE FROM object_track_runs WHERE video_id IN (OLD.video_id,NEW.video_id); END;
"""


@dataclass
class Track:
    label: str
    # History contains observations only. An estimate never supports a subsequent link.
    observations: list = field(default_factory=list)
    estimates: list = field(default_factory=list)


def displaced_pedestrian(first, second, following, time_ratio):
    # At 2 FPS a narrow pedestrian can move more than its own width between samples.
    # Require a third measured box continuing the motion before starting this link.
    l, t, r, b = second
    w, h = r-l, b-t
    old_w, old_h = first[2]-first[0], first[3]-first[1]
    dx = (l+r-first[0]-first[2]) / 2
    dy = (t+b-first[1]-first[3]) / 2
    if not (.6 <= w/old_w <= 1.7 and .6 <= h/old_h <= 1.7
            and abs(dx) <= 2.5 * (w+old_w)/2 and abs(dy) <= .45 * (h+old_h)/2):
        return 0
    predicted = (l+dx*time_ratio, t+dy*time_ratio, r+dx*time_ratio, b+dy*time_ratio)
    support = sorted((overlap(predicted, other) for label, other in following if label == "pedestrian"), reverse=True)
    if not support or support[0] < .35 or (len(support) > 1 and support[0]-support[1] < .08):
        return 0
    return .25 + .15 * support[0]


def association_score(track, box, ordinal, stamps):
    last, previous_box = track.observations[-1]
    direct = overlap(previous_box, box)
    if len(track.observations) == 1:
        return direct if ordinal == last + 1 and direct >= .28 else 0
    before, older_box = track.observations[-2]
    dt = (stamps[ordinal] - stamps[last]) / (stamps[last] - stamps[before])
    dx = (previous_box[0] + previous_box[2] - older_box[0] - older_box[2]) * .5 * dt
    dy = (previous_box[1] + previous_box[3] - older_box[1] - older_box[3]) * .5 * dt
    l, t, r, b = previous_box
    predicted = overlap((l+dx, t+dy, r+dx, b+dy), box)
    if ordinal == last + 2:
        # Only bridge after two consecutive observations with consistent motion.
        return predicted if before == last - 1 and predicted >= .45 else 0
    score = max(predicted, .9 * direct)
    return score if score >= .25 else 0


def unambiguous_best(candidates):
    if not candidates:
        return None
    ranked = sorted(candidates, reverse=True)
    if len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .08:
        return ranked[0][1]
    return None


def build_tracks(stamps, detections, fps):
    """Yield (track ID, sample ordinal, class, estimated flag, coordinates)."""
    frames = defaultdict(list)
    for ordinal, label, *coords in detections:
        if label in LABELS and coords[0] < coords[2] and coords[1] < coords[3]:
            frames[ordinal].append((label, tuple(coords)))
    tracks = []
    active = []
    for ordinal in sorted(frames):
        hits = sorted(set(frames[ordinal]))
        stamp = stamps[ordinal]
        active = [i for i in active if ordinal - tracks[i].observations[-1][0] <= 2 and
                  stamp - stamps[tracks[i].observations[-1][0]] <= min(1_250_000, 2_500_000 / fps)]
        by_track, by_hit = defaultdict(list), defaultdict(list)
        gaps = {}
        for i in active:
            track = tracks[i]
            last, last_box = track.observations[-1]
            for j, (label, box) in enumerate(hits):
                if track.label != label:
                    continue
                score = association_score(track, box, ordinal, stamps)
                if not score and track.label == "pedestrian" and ordinal == last + 1 and ordinal+1 in frames:
                    dt = stamps[ordinal+1] - stamp
                    if 0 < dt <= min(1_250_000, 1_500_000 / fps):
                        score = displaced_pedestrian(last_box, box, frames[ordinal+1], dt / (stamp - stamps[last]))
                if not score:
                    continue
                if ordinal == last + 2:
                    fraction = (stamps[last+1] - stamps[last]) / (stamp - stamps[last])
                    middle = tuple(a + (b-a)*fraction for a, b in zip(last_box, box))
                    if any(overlap(middle, other) >= .3 for _, other in frames.get(last+1, ())):
                        continue
                    gaps[i,j] = middle
                by_track[i].append((score,j))
                by_hit[j].append((score,i))

        for j, (label, box) in enumerate(hits):
            i = unambiguous_best(by_hit[j])
            if i is None or unambiguous_best(by_track[i]) != j:
                i = len(tracks)
                tracks.append(Track(label))
                active.append(i)
            elif (i,j) in gaps:
                tracks[i].estimates.append((ordinal - 1, gaps[i,j]))
            tracks[i].observations.append((ordinal, box))

    for track_id, track in enumerate(tracks, 1):
        if len(track.observations) >= 2:
            for estimated, samples in ((0, track.observations), (1, track.estimates)):
                for ordinal, box in samples:
                    yield track_id, ordinal, track.label, estimated, *box


def rebuild(db, video_id):
    """Called under the index asset lock, in the same transaction as the detections."""
    video = db.execute("SELECT shard,fps FROM videos WHERE id=?", (video_id,)).fetchone()
    stamps = [r[0] for r in db.execute("SELECT timestamp_us FROM frames WHERE video_id=? ORDER BY ordinal", (video_id,))]
    detections = db.execute("SELECT ordinal,label,x1,y1,x2,y2 FROM detections WHERE video_id=?", (video_id,))
    db.execute("DELETE FROM object_track_runs WHERE video_id=?", (video_id,))
    db.execute("INSERT INTO object_track_runs VALUES (?,?,?,?)", (video_id, video[0], VERSION, uuid4().hex))
    db.executemany("INSERT INTO object_track_samples VALUES (?,?,?,?,?,?,?,?,?)",
                   ((video_id, *row) for row in build_tracks(stamps, detections, video[1])))


def backfill(db):
    db.execute("BEGIN IMMEDIATE")
    missing = db.execute("""SELECT v.id FROM videos v LEFT JOIN object_track_runs t ON t.video_id=v.id
                            WHERE t.video_id IS NULL OR t.version!=? OR t.shard!=v.shard""", (VERSION,)).fetchall()
    for (video_id,) in missing:
        rebuild(db, video_id)
