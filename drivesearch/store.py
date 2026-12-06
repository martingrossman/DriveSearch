from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

if fcntl is None:
    import ctypes
    import ctypes.wintypes
    import msvcrt

    _LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    _LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.wintypes.LPVOID),
            ("InternalHigh", ctypes.wintypes.LPVOID),
            ("Offset", ctypes.wintypes.DWORD),
            ("OffsetHigh", ctypes.wintypes.DWORD),
            ("hEvent", ctypes.wintypes.HANDLE),
        ]

    def _file_lock(handle, shared=False, blocking=True):
        flags = 0 if shared else _LOCKFILE_EXCLUSIVE_LOCK
        if not blocking:
            flags |= _LOCKFILE_FAIL_IMMEDIATELY
        ov = _OVERLAPPED()
        osfhandle = msvcrt.get_osfhandle(handle.fileno())
        res = ctypes.windll.kernel32.LockFileEx(
            osfhandle, flags, 0, 0, 1, ctypes.byref(ov)
        )
        if not res:
            err = ctypes.GetLastError()
            if not blocking and err in (33, 167):
                raise BlockingIOError("Resource temporarily unavailable")
            raise OSError(f"LockFileEx failed with error {err}")

    def _file_unlock(handle):
        try:
            ov = _OVERLAPPED()
            osfhandle = msvcrt.get_osfhandle(handle.fileno())
            ctypes.windll.kernel32.UnlockFileEx(
                osfhandle, 0, 0, 1, ctypes.byref(ov)
            )
        except OSError:
            pass
else:
    def _file_lock(handle, shared=False, blocking=True):
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            mode |= fcntl.LOCK_NB
        fcntl.flock(handle, mode)

    def _file_unlock(handle):
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            pass

from .config import DATA, INDEX, VIDEOS, selected_source
from .encounters import encounter_frames

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    modified INTEGER NOT NULL,
    fps REAL NOT NULL,
    model TEXT NOT NULL,
    shard TEXT NOT NULL UNIQUE,
    duration REAL NOT NULL,
    frame_count INTEGER NOT NULL,
    vector_bytes INTEGER NOT NULL,
    thumbnail_bytes INTEGER NOT NULL,
    proxy_bytes INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    timestamp_us INTEGER NOT NULL,
    PRIMARY KEY (video_id, ordinal)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS detections (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detections_lookup ON detections(video_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_detections_label ON detections(label, video_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_frames_time ON frames(video_id, timestamp_us);
CREATE TABLE IF NOT EXISTS headlight_runs (
    video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
    shard TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS headlight_pairs (
    shard TEXT NOT NULL REFERENCES headlight_runs(shard) ON DELETE CASCADE,
    start_us INTEGER NOT NULL, end_us INTEGER NOT NULL,
    lx REAL NOT NULL, ly REAL NOT NULL, rx REAL NOT NULL, ry REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_headlight_time ON headlight_pairs(shard, start_us);
CREATE TABLE IF NOT EXISTS vehicle_light_runs (
    shard TEXT PRIMARY KEY REFERENCES headlight_runs(shard) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS taillight_pairs (
    shard TEXT NOT NULL REFERENCES vehicle_light_runs(shard) ON DELETE CASCADE,
    start_us INTEGER NOT NULL, end_us INTEGER NOT NULL,
    lx REAL NOT NULL, ly REAL NOT NULL, rx REAL NOT NULL, ry REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_taillight_time ON taillight_pairs(shard, start_us);
CREATE VIEW IF NOT EXISTS vehicle_lamps AS
    SELECT *, 'headlight' AS kind FROM headlight_pairs
    UNION ALL SELECT *, 'taillight' AS kind FROM taillight_pairs;
CREATE TABLE IF NOT EXISTS vehicle_encounters (
    shard TEXT NOT NULL REFERENCES vehicle_light_runs(shard) ON DELETE CASCADE,
    track INTEGER NOT NULL, ordinal INTEGER NOT NULL, evidence INTEGER NOT NULL,
    PRIMARY KEY (shard, track, ordinal)
) WITHOUT ROWID;
"""


class Store:
    def __init__(self, root=None, videos=None, *, single_file=None, review=False):
        if root is None and videos is None and single_file is None:
            selection = selected_source()
            if selection == DATA / "prq" or review:
                review = True
                videos = DATA / "prq"
                root = INDEX / "prq-review"
            else:
                single_file = selection
        self.review = review
        self.single_file = Path(single_file).resolve() if single_file is not None else None
        self.videos = Path(videos or (DATA if self.single_file else VIDEOS)).resolve()
        if root is None:
            root = INDEX
            if self.single_file:
                relative = self.single_file.relative_to(self.videos).as_posix()
                key = hashlib.sha256(relative.encode("utf-8")).hexdigest()
                root = INDEX / "sources" / key
        self.root = Path(root)
        self.shards = self.root / "shards"
        self.database = self.root / "metadata.sqlite3"
        self.progress = self.root / "progress.json"
        if review:
            self.annotations = self.videos.parent / "annotations" / (self.videos.name + ".sqlite3")
        self.shards.mkdir(parents=True, exist_ok=True)
        if not review:
            self.videos.mkdir(parents=True, exist_ok=True)
        with self.lock("assets"):
            with self.connect() as db:
                db.execute("PRAGMA journal_mode = WAL")
                cols = [r[1] for r in db.execute("PRAGMA table_info(detections)").fetchall()]
                if cols and "x1" not in cols:
                    db.execute("DROP TABLE detections")
                db.executescript(SCHEMA)
                if self.review:
                    from .review import SCHEMA as REVIEW_SCHEMA
                    from . import annotations, object_tracks, weak_vehicles
                    annotations.initialize(db, self.annotations)
                    db.commit()
                    db.executescript(REVIEW_SCHEMA + object_tracks.SCHEMA + weak_vehicles.SCHEMA)
                    object_tracks.backfill(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def lock(self, name, shared=False, blocking=True):
        with (self.root / f"{name}.lock").open("a+b") as handle:
            _file_lock(handle, shared=shared, blocking=blocking)
            try:
                yield
            finally:
                _file_unlock(handle)

    def rows(self):
        with self.connect() as db:
            return {row["path"]: dict(row) for row in db.execute("SELECT * FROM videos")}

    def timestamps(self, video_id, db):
        return [r[0] for r in db.execute(
            "SELECT timestamp_us FROM frames WHERE video_id = ? ORDER BY ordinal", (video_id,),
        )]

    def matching_ordinals(self, video_id, labels, db):
        if not labels:
            return None
        has_detections = db.execute("SELECT 1 FROM detections WHERE video_id = ? LIMIT 1", (video_id,)).fetchone()
        if not has_detections:
            return set() if self.review else None
        placeholders = ", ".join("?" for _ in labels)
        cursor = db.execute(
            f"SELECT ordinal FROM detections "
            f"WHERE video_id = ? AND label IN ({placeholders}) "
            f"GROUP BY ordinal HAVING COUNT(DISTINCT label) = ?",
            (video_id, *labels, len(labels)),
        )
        return {r[0] for r in cursor}

    def frame_boxes(self, video_id, ordinal, db=None):
        query = "SELECT label, confidence, x1, y1, x2, y2 FROM detections WHERE video_id = ? AND ordinal = ?"
        if db is not None:
            rows = db.execute(query, (video_id, ordinal)).fetchall()
        else:
            with self.connect() as conn:
                rows = conn.execute(query, (video_id, ordinal)).fetchall()
        return [
            {
                "label": r[0],
                "confidence": round(float(r[1]), 3),
                "box": [round(float(r[2]), 4), round(float(r[3]), 4), round(float(r[4]), 4), round(float(r[5]), 4)],
            }
            for r in rows
        ]

    def playback_boxes(self, video_id, shard, start_us, end_us):
        """Return the visible span of each detected sample in this playback window."""
        with self.connect() as db:
            rows = db.execute("""
                SELECT f.timestamp_us AS start_us,
                       min(coalesce(n.timestamp_us, round(v.duration * 1000000)),
                           f.timestamp_us + round(1000000 / v.fps)) AS end_us,
                       d.label, d.confidence, d.x1, d.y1, d.x2, d.y2
                FROM videos v JOIN frames f ON f.video_id = v.id
                JOIN detections d ON d.video_id = f.video_id AND d.ordinal = f.ordinal
                LEFT JOIN frames n ON n.video_id = f.video_id AND n.ordinal = f.ordinal + 1
                WHERE v.id = ? AND v.shard = ?
                  AND f.timestamp_us >= ? - cast(1000000 / v.fps AS INTEGER) - 1 AND f.timestamp_us < ?
                ORDER BY f.timestamp_us
            """, (video_id, shard, start_us, end_us))
            samples = []
            for r in rows:
                if r["end_us"] <= start_us:
                    continue
                if not samples or samples[-1]["start_us"] != r["start_us"]:
                    samples.append({"start_us": r["start_us"], "end_us": r["end_us"], "boxes": []})
                samples[-1]["boxes"].append({"label": r["label"], "confidence": round(r["confidence"], 3),
                                             "box": [r["x1"], r["y1"], r["x2"], r["y2"]]})
        return samples

    def headlights_indexed(self, shard):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM vehicle_light_runs WHERE shard = ?", (shard,)).fetchone() is not None

    @staticmethod
    def save_headlights(db, video_id, shard, pairs):
        db.execute("DELETE FROM headlight_runs WHERE video_id = ?", (video_id,))
        if pairs is not None:
            db.execute("INSERT INTO headlight_runs VALUES (?, ?)", (video_id, shard))
            db.execute("INSERT INTO vehicle_light_runs VALUES (?)", (shard,))
            by_kind = {"headlight": [], "taillight": []}
            for pair in pairs:
                # Older callers supplied the six coordinates and times for white lamps only.
                kind = pair[6] if len(pair) == 7 else "headlight"
                by_kind[kind].append((shard, *pair[:6]))
            for kind, table in (("headlight", "headlight_pairs"), ("taillight", "taillight_pairs")):
                db.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?)",
                               by_kind[kind])
            Store.rebuild_encounters(db, video_id, shard)

    @staticmethod
    def rebuild_encounters(db, video_id, shard):
        db.execute("DELETE FROM vehicle_encounters WHERE shard=?", (shard,))
        rows = db.execute("""
            SELECT f.ordinal, f.timestamp_us, 'car', d.x1, d.y1, d.x2, d.y2
            FROM detections d JOIN frames f USING(video_id, ordinal)
            WHERE d.video_id = ? AND d.label = 'car'
            UNION ALL
            SELECT f.ordinal, f.timestamp_us, p.kind, p.lx, p.ly, p.rx, p.ry
            FROM vehicle_lamps p JOIN frames f ON f.video_id = ?
                AND f.timestamp_us >= p.start_us AND f.timestamp_us < p.end_us
            WHERE p.shard = ? ORDER BY 1
        """, (video_id, video_id, shard))
        fps = db.execute("SELECT fps FROM videos WHERE id = ?", (video_id,)).fetchone()[0]
        db.executemany("INSERT INTO vehicle_encounters VALUES (?, ?, ?, ?)",
                       ((shard, *item) for item in encounter_frames(rows, fps)))

    def headlight_ordinals(self, row, db, kind="headlight"):
        return {r[0] for r in db.execute("""
            SELECT DISTINCT f.ordinal FROM vehicle_lamps p JOIN frames f
            ON f.video_id = ? AND f.timestamp_us >= p.start_us AND f.timestamp_us < p.end_us
            WHERE p.shard = ? AND (? = 'all' OR p.kind = ?)
        """, (row["id"], row["shard"], kind, kind))}

    def headlight_window(self, video_id, shard, start, end, db, kind="headlight"):
        from .headlights import PERIOD_US
        rows = db.execute("""
            SELECT p.* FROM vehicle_lamps p JOIN videos v ON v.shard = p.shard
            WHERE v.id = ? AND p.shard = ? AND p.start_us > ? AND p.start_us < ? AND p.end_us > ?
              AND (? = 'all' OR p.kind = ?)
            ORDER BY p.start_us
        """, (video_id, shard, start - PERIOD_US, end, start, kind, kind))
        return [{"start_us": r["start_us"], "end_us": r["end_us"], "kind": r["kind"],
                 "points": [r["lx"], r["ly"], r["rx"], r["ry"]]} for r in rows]

    def publish(self, row, timestamps, detections=None, headlights=None, review_scores=None, box_evidence=None):
        keys = tuple(row)
        columns = ", ".join(keys)
        parameters = ", ".join("?" for _ in keys)
        updates = ", ".join(f"{key} = excluded.{key}" for key in keys if key != "path")
        with self.lock("assets"):
            with self.connect() as db:
                previous = db.execute("SELECT shard FROM videos WHERE path = ?", (row["path"],)).fetchone()
                cursor = db.execute(
                    f"INSERT INTO videos ({columns}) VALUES ({parameters}) "
                    f"ON CONFLICT(path) DO UPDATE SET {updates} RETURNING id",
                    tuple(row.values()),
                )
                video_id = cursor.fetchone()[0]
                cursor.close()
                db.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
                db.executemany(
                    "INSERT INTO frames VALUES (?, ?, ?)",
                    ((video_id, ordinal, stamp) for ordinal, stamp in enumerate(timestamps)),
                )
                db.execute("DELETE FROM detections WHERE video_id = ?", (video_id,))
                if detections:
                    db.executemany(
                        "INSERT INTO detections VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        ((video_id, ordinal, label, conf, x1, y1, x2, y2)
                         for ordinal, label, conf, x1, y1, x2, y2 in detections),
                    )
                self.save_headlights(db, video_id, row["shard"], headlights)
                if self.review:
                    from . import object_tracks
                    from .review import publish_evidence
                    object_tracks.rebuild(db, video_id)
                    publish_evidence(db, video_id, self.videos / row["path"], row, timestamps, review_scores)
                    if box_evidence is None:
                        db.execute("DELETE FROM review_verification WHERE video_id=?", (video_id,))
                    else:
                        from .road_verification import save_verification
                        save_verification(db, video_id, row["shard"], box_evidence)
            if previous:
                shutil.rmtree(self.shards / previous["shard"], ignore_errors=True)

    def prune(self, removed):
        with self.lock("assets"):
            with self.connect() as db:
                db.executemany("DELETE FROM videos WHERE id = ?", ((r["id"],) for r in removed))
                active = {r[0] for r in db.execute("SELECT shard FROM videos")}
            for path in self.shards.iterdir():
                if path.name not in active and path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path, ignore_errors=True)

    def video(self, video_id, shard):
        with self.connect() as db:
            row = db.execute("SELECT * FROM videos WHERE id = ? AND shard = ?", (video_id, shard)).fetchone()
        return dict(row) if row else None

    def source(self, row):
        path = (self.videos / row["path"]).resolve()
        if path.is_relative_to(self.videos):
            try:
                signature = path.stat()
            except FileNotFoundError:
                return None
            if (signature.st_size, signature.st_mtime_ns) == (row["size"], row["modified"]):
                return path
        return None

    def stats(self):
        with self.lock("assets", shared=True), self.connect() as db:
            details = dict(db.execute("""
                SELECT count(*) videos, coalesce(sum(frame_count),0) frames,
                    coalesce(sum(duration),0) duration,
                    coalesce(sum(vector_bytes),0) vector_bytes,
                    coalesce(sum(thumbnail_bytes),0) thumbnail_bytes,
                    coalesce(sum(proxy_bytes),0) proxy_bytes,
                    coalesce(sum(size),0) video_bytes
                FROM videos
            """).fetchone())
            details["indexed_fps"] = [r[0] for r in db.execute("SELECT DISTINCT fps FROM videos ORDER BY fps")]
            details["sqlite_bytes"] = sum(
                path.stat().st_size for path in self.root.glob("metadata.sqlite3*")
                if not path.name.endswith("-shm")
            )
        return details

    def save_progress(self, progress):
        destinations = [self.progress]
        if progress["state"] == "finished" and progress.get("indexed"):
            destinations.append(self.root / "last-successful-index.json")
        for path in destinations:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(progress), encoding="utf-8")
            temp.replace(path)

    def read_progress(self):
        if not self.progress.exists():
            return {"state": "idle"}
        progress = json.loads(self.progress.read_text(encoding="utf-8"))
        if progress["state"] == "running":
            try:
                with self.lock("index", blocking=False):
                    # Read again in case a worker finished between read and lock acquisition.
                    progress = json.loads(self.progress.read_text(encoding="utf-8"))
                    if progress["state"] == "running":
                        progress["state"] = "interrupted"
            except BlockingIOError:
                pass
        return progress
