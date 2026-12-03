from __future__ import annotations

import fcntl
import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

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
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            mode |= fcntl.LOCK_NB
        with (self.root / f"{name}.lock").open("a+b") as handle:
            fcntl.flock(handle, mode)
            yield

    def rows(self):
        with self.connect() as db:
            return {row["path"]: dict(row) for row in db.execute("SELECT * FROM videos")}

    def timestamps(self, video_id, db):
        return [r[0] for r in db.execute(
            "SELECT timestamp_us FROM frames WHERE video_id = ? ORDER BY ordinal", (video_id,),
        )]

    def publish(self, row, timestamps):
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
        temp.write_text(json.dumps(progress))
        temp.replace(self.progress)

    def read_progress(self):
        if not self.progress.exists():
            return {"state": "idle"}
        progress = json.loads(self.progress.read_text())
        if progress["state"] == "running":
            try:
                with self.lock("index", blocking=False):
                    # Read again in case a worker finished between read and lock acquisition.
                    progress = json.loads(self.progress.read_text())
                    if progress["state"] == "running":
                        progress["state"] = "interrupted"
            except BlockingIOError:
                pass
        return progress
