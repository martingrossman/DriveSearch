import tempfile
import unittest
from pathlib import Path

from drivesearch.store import Store


class StoreTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.store = Store(base / "index", base / "videos")
        self.source = self.store.videos / "drive.mp4"
        self.source.write_bytes(b"fixture")
        self.stat = self.source.stat()

    def publish(self, shard, fps, timestamps):
        (self.store.shards / shard).mkdir()
        self.store.publish({
            "path": self.source.name, "size": self.stat.st_size, "modified": self.stat.st_mtime_ns,
            "fps": fps, "model": "fixture", "shard": shard, "duration": 3,
            "frame_count": len(timestamps), "vector_bytes": len(timestamps) * 1536,
            "thumbnail_bytes": 100, "proxy_bytes": 0,
        }, timestamps)
        return self.store.rows()[self.source.name]

    def test_replace_and_remove(self):
        old = self.publish("old", 1, [0, 1_000_000, 2_000_000])
        current = self.publish("current", 0.5, [0, 2_000_000])
        self.assertEqual(old["id"], current["id"])
        self.assertIsNone(self.store.video(old["id"], "old"))
        self.assertFalse((self.store.shards / "old").exists())
        self.assertEqual(self.store.source(current), self.source)
        with self.store.connect() as db:
            self.assertEqual(self.store.timestamps(current["id"], db), [0, 2_000_000])
        self.assertEqual(self.store.stats()["indexed_fps"], [0.5])
        self.assertEqual(self.store.stats()["frames"], 2)
        self.source.write_bytes(b"changed contents")
        self.assertIsNone(self.store.source(current))
        self.store.prune([current])
        self.assertFalse(self.store.rows())
        self.assertFalse((self.store.shards / "current").exists())
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM frames").fetchone()[0], 0)

    def test_progress_detects_interrupted_worker(self):
        self.store.save_progress({"state": "running"})
        with self.store.lock("index"):
            self.assertEqual(self.store.read_progress()["state"], "running")
        self.assertEqual(self.store.read_progress()["state"], "interrupted")

    def test_playback_boxes_use_capture_times_across_window_boundaries(self):
        row = self.publish("timed", 10, [9_940_000, 10_024_000, 10_400_000])
        with self.store.connect() as db:
            db.execute("UPDATE videos SET duration = 11 WHERE id = ?", (row["id"],))
            db.executemany("INSERT INTO detections VALUES (?, ?, 'car', .8, .1, .2, .3, .4)",
                           [(row["id"], 0), (row["id"], 1)])
        window = self.store.playback_boxes(row["id"], "timed", 10_000_000, 20_000_000)
        self.assertEqual([(s["start_us"], s["end_us"]) for s in window],
                         [(9_940_000, 10_024_000), (10_024_000, 10_124_000)])
        self.assertEqual(window[0]["boxes"][0]["label"], "car")
        self.assertEqual(self.store.playback_boxes(row["id"], "old", 0, 10_000_000), [])
        self.store.save_progress({"state": "finished"})
        self.assertEqual(self.store.read_progress()["state"], "finished")

    def test_detections_and_matching_ordinals(self):
        row = self.publish("det_shard", 1, [0, 1_000_000, 2_000_000])
        video_id = row["id"]
        detections = [
            (1, "pedestrian", 0.85, 0.1, 0.2, 0.3, 0.4),
            (2, "car", 0.90, 0.2, 0.3, 0.5, 0.6),
            (2, "pedestrian", 0.75, 0.4, 0.5, 0.6, 0.7),
        ]
        self.store.publish({
            "path": self.source.name, "size": self.stat.st_size, "modified": self.stat.st_mtime_ns,
            "fps": 1, "model": "fixture", "shard": "det_shard", "duration": 3,
            "frame_count": 3, "vector_bytes": 3 * 1536,
            "thumbnail_bytes": 100, "proxy_bytes": 0,
        }, [0, 1_000_000, 2_000_000], detections)
        with self.store.connect() as db:
            self.assertEqual(self.store.matching_ordinals(video_id, ["pedestrian"], db), {1, 2})
            self.assertEqual(self.store.matching_ordinals(video_id, ["car"], db), {2})
            self.assertEqual(self.store.matching_ordinals(video_id, ["pedestrian", "car"], db), {2})
            self.assertEqual(self.store.matching_ordinals(video_id, ["bicycle"], db), set())
        boxes = self.store.frame_boxes(video_id, 1)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["label"], "pedestrian")
        self.assertEqual(boxes[0]["box"], [0.1, 0.2, 0.3, 0.4])
