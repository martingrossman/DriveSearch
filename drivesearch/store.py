from __future__ import annotations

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

from .config import INDEX, VIDEOS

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
"""


class Store:
    def __init__(self, root=INDEX, videos=VIDEOS):
        self.root = Path(root)
        self.videos = Path(videos).resolve()
        self.shards = self.root / "shards"
        self.database = self.root / "metadata.sqlite3"
        self.progress = self.root / "progress.json"
        self.shards.mkdir(parents=True, exist_ok=True)
        self.videos.mkdir(parents=True, exist_ok=True)
        with self.lock("assets"):
            with self.connect() as db:
                db.execute("PRAGMA journal_mode = WAL")
                cols = [r[1] for r in db.execute("PRAGMA table_info(detections)").fetchall()]
                if cols and "x1" not in cols:
                    db.execute("DROP TABLE detections")
                db.executescript(SCHEMA)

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
            return None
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

    def publish(self, row, timestamps, detections=None):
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
        temp = self.progress.with_suffix(".tmp")
        temp.write_text(json.dumps(progress), encoding="utf-8")
        temp.replace(self.progress)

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
