import os
import shutil
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from drivesearch.review import PROMPTS
from drivesearch.store import Store
from drivesearch.web import create_app
from test_review import camera


class ReviewDecisionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        inputs = root / "prq"
        inputs.mkdir()
        self.path = inputs / "rain.parquet"
        camera(self.path, "red")
        self.store = Store(root / "index", inputs, review=True)
        self.publish("first")
        self.client = TestClient(create_app(self.store, Mock(device="cpu")), base_url="http://127.0.0.1")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def publish(self, shard, fps=2, x=.1):
        stat = self.path.stat()
        stamps = [0, 575000] if fps == 2 else [0, 100000, 575000]
        ordinal = len(stamps) - 1
        row = dict(path=self.path.name, size=stat.st_size, modified=stat.st_mtime_ns, fps=fps, duration=1,
                   model="test", shard=shard, frame_count=len(stamps), vector_bytes=0, thumbnail_bytes=0, proxy_bytes=0)
        self.store.publish(row, stamps, [(ordinal, "bus", .8219, x, .2, .5, .6), (ordinal, "car", .3, .5, .6, .9, .8)],
                           [], np.zeros((len(stamps), len(PROMPTS))))

    def page(self, **params):
        answer = self.client.get("/api/review/frames", params={"model": "yolo", **params})
        answer.raise_for_status()
        return answer.json()

    def save(self, frame, box, status, corrected=None):
        path = f"/api/review/frames/{frame['video_id']}/{frame['shard']}/{frame['ordinal']}/decision"
        return self.client.put(path, json={"label":box["label"], "box":box["box"], "revision":box["revision"],
                                           "status":status, "corrected_label":corrected})

    def test_edit_filter_conflict_undo_and_raw_prediction(self):
        frame = self.page()["items"][0]
        bus, car = frame["boxes"]
        answer = self.save(frame, bus, "relabeled", "  Delivery   VAN ")
        self.assertEqual(answer.json(), dict(status="relabeled", corrected_label="delivery van", revision=1))
        self.assertEqual(self.save(frame, bus, "relabeled", "delivery van").json(), answer.json())
        self.assertEqual(self.save(frame, bus, "false_positive").status_code, 409)
        self.assertEqual(self.page(label="bus", status="pending")["total"], 0)
        self.assertEqual(self.page(label="car", status="relabeled")["total"], 0)
        self.assertEqual(self.page(label="bus", status="relabeled")["total"], 1)
        self.assertEqual(self.page(label="car", status="pending")["total"], 1)
        self.assertEqual(self.save(frame, car, "false_positive").status_code, 200)
        self.assertEqual(self.page(status="pending")["total"], 0)
        opts = self.client.get("/api/review/options").json()
        self.assertEqual(opts["reviewed"], 2)
        self.assertIn("delivery van", opts["classes"])
        updated = self.page()["items"][0]["boxes"]
        self.assertEqual(self.save(frame, updated[0], "correct").status_code, 200)
        self.assertEqual(self.save(frame, updated[1], "pending").status_code, 200)
        self.assertEqual(self.page(status="correct")["total"], 1)
        with self.store.connect() as db:
            raw = [(r[0], r[1]) for r in db.execute("SELECT label,confidence FROM detections ORDER BY confidence DESC")]
            self.assertEqual(raw, [("bus", .8219), ("car", .3)])
        self.assertEqual(self.save(frame, bus, "relabeled", "   ").status_code, 422)
        self.assertEqual(self.save(frame, car, "false_positive", "truck").status_code, 422)
        self.assertEqual(self.save(frame, dict(bus, box=[0,0,1,1]), "correct").status_code, 409)

    def test_reindex_reattaches_only_same_source_timestamp_and_box(self):
        frame = self.page()["items"][0]
        self.save(frame, frame["boxes"][0], "false_positive").raise_for_status()
        self.publish("second", fps=10)
        saved = self.page(status="false_positive")["items"][0]
        self.assertEqual((saved["ordinal"], saved["timestamp_us"]), (2, 575000))
        self.assertEqual(self.save(frame, frame["boxes"][0], "correct").status_code, 409)
        self.publish("third", fps=10, x=.2)
        self.assertEqual(self.page(status="false_positive")["total"], 0)
        stamp = self.path.stat().st_mtime_ns + 10_000_000_000
        os.utime(self.path, ns=(stamp, stamp))
        self.publish("new-source")
        self.assertEqual(self.page(status="false_positive")["total"], 0)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM review_decisions").fetchone()[0], 1)

    def test_backup_history_and_rebuild_from_an_empty_index(self):
        frame = self.page()["items"][0]
        bus, car = frame["boxes"]
        self.save(frame, bus, "relabeled", "truck").raise_for_status()
        self.save(frame, car, "false_positive").raise_for_status()
        # A retry cannot add a second revision.
        self.save(frame, car, "false_positive").raise_for_status()
        snapshot = self.client.get("/api/review/annotations.sqlite3")
        snapshot.raise_for_status()
        backup_file = self.path.parent.parent / "download.sqlite3"
        backup_file.write_bytes(snapshot.content)
        with closing(sqlite3.connect(backup_file)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM decision_history").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT human_label FROM latest_decisions WHERE predicted_label='bus'").fetchone()[0], "truck")

        car = self.page()["items"][0]["boxes"][1]
        self.save(frame, car, "pending").raise_for_status()
        report = self.client.get("/api/review/report").json()
        self.assertEqual((report["saved"], report["revisions"], report["in_index"]), (1, 3, 1))
        self.assertEqual(report["relabels"], [dict(label="bus", corrected_label="truck", count=1)])
        self.assertEqual(report["classes"], [dict(label="bus", reviewed=1, correct=0, relabeled=1, false_positive=0)])

        root, inputs = self.store.root, self.store.videos
        shutil.rmtree(root)  # Only the temporary model index. Keep sources and human annotations.
        self.store = Store(root, inputs, review=True)
        from drivesearch.annotations import report as read_report
        empty = read_report(self.store)
        self.assertEqual((empty["saved"], empty["in_index"], empty["revisions"]), (1, 0, 3))
        self.publish("rebuilt", fps=10)
        boxes = self.page()["items"][0]["boxes"]
        self.assertEqual([(b["status"], b["corrected_label"], b["revision"]) for b in boxes],
                         [("relabeled", "truck", 1), ("pending", None, 2)])
        self.assertEqual(self.page(status="pending", label="bus")["total"], 0)

    def test_legacy_migration_preserves_existing_revision(self):
        from drivesearch.annotations import COLUMNS, KEY_SQL
        legacy = self.path.parent.parent / "old-index"
        legacy.mkdir()
        stat = self.path.stat()
        with closing(sqlite3.connect(legacy / "metadata.sqlite3")) as db, db:
            db.execute(f"CREATE TABLE review_decisions ({COLUMNS}, PRIMARY KEY ({KEY_SQL})) WITHOUT ROWID")
            db.execute("CREATE VIEW legacy_reader AS SELECT * FROM review_decisions")
            db.execute("INSERT INTO review_decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (self.path.name, stat.st_size, stat.st_mtime_ns, 575000, "bus", .1, .2, .5, .6,
                        .8219, "relabeled", "truck", 4, "2026-12-01T10:00:00Z"))
        for _ in range(2):
            migrated = Store(legacy, self.path.parent, review=True)
        with migrated.connect() as db:
            self.assertEqual(db.execute("SELECT revision FROM legacy_reader").fetchone()[0], 4)
            self.assertEqual(db.execute("SELECT corrected_label FROM review_decisions").fetchone()[0], "truck")
        with closing(sqlite3.connect(migrated.annotations)) as db:
            self.assertEqual(db.execute("SELECT revision,updated_at FROM decision_history").fetchall(),
                             [(4, "2026-12-01T10:00:00Z")])

    def test_weak_vehicle_filter_and_durable_decision(self):
        def publish_candidates(shard):
            video = self.store.rows()[self.path.name]["id"]
            with self.store.connect() as db:
                db.execute("INSERT INTO weak_vehicle_runs VALUES (?,?,1)", (video,shard))
                db.executemany("INSERT INTO weak_vehicle_boxes VALUES (?,?,?,?,?,?,?,?,?)", [
                    (video,0,"car",.19,.1,.2,.3,.4,"adjacent detection"),
                    (video,0,"truck",.13,.6,.2,.8,.4,"")])

        publish_candidates("first")
        frame = self.page(model="candidates")["items"][0]
        self.assertEqual([(b["label"],b["support"]) for b in frame["boxes"]], [("car","adjacent detection")])
        self.assertEqual(self.page(model="candidates",support="unsupported")["items"][0]["boxes"][0]["label"], "truck")
        self.save(frame, frame["boxes"][0], "relabeled", "van").raise_for_status()
        self.assertEqual(self.page(model="candidates", status="pending")["total"], 0)
        self.assertEqual(self.page(status="relabeled")["total"], 0)
        self.assertEqual(self.client.get("/api/review/report").json()["in_index"], 1)
        self.publish("second")
        self.assertEqual(self.page(model="candidates")["total"], 0)
        publish_candidates("second")
        saved = self.page(model="candidates",status="relabeled")["items"][0]["boxes"][0]
        self.assertEqual((saved["corrected_label"], saved["revision"]), ("van",1))

    def test_failed_write_rolls_back_both_files(self):
        with self.store.connect() as db:
            db.execute("""CREATE TRIGGER simulate_full_disk BEFORE INSERT ON review_decision_cache
                          BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        frame = self.page()["items"][0]
        self.assertEqual(self.save(frame, frame["boxes"][0], "correct").status_code, 503)
        self.assertEqual(self.page(status="pending", label="bus")["total"], 1)
        self.assertEqual(self.client.get("/api/review/report").json()["revisions"], 0)
