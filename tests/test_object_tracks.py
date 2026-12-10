import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image

from drivesearch.object_tracks import build_tracks
from drivesearch.store import Store
from drivesearch.web import create_app


def hit(i, label, left, width=.14):
    return i, label, left, .3, left + width, .7


class ObjectTracksTest(unittest.TestCase):
    def test_interpolation_is_bracketed_and_uses_capture_time(self):
        stamps = [0, 500000, 900000, 1500000, 2000000]
        hits = [hit(0, "truck", .2), hit(1, "truck", .22), hit(3, "truck", .26)]
        rows = list(build_tracks(stamps, hits, 2))
        self.assertEqual(len({r[0] for r in rows}), 1)
        self.assertEqual([r[1] for r in rows if not r[3]], [0,1,3])
        estimates = [r for r in rows if r[3]]
        self.assertEqual(len(estimates), 1)
        self.assertEqual(estimates[0][1:4], (2, "truck", 1))
        self.assertAlmostEqual(estimates[0][4], .236)
        self.assertEqual(rows, list(build_tracks(stamps, list(reversed(hits)), 2)))
        for interrupted in (hits[:2] + [hit(4,"truck",.28)], hits + [hit(2,"bus",.24)]):
            self.assertFalse(any(r[3] for r in build_tracks(stamps, interrupted, 2)))
        self.assertFalse(any(r[3] for r in build_tracks([0,500000,1000000,2700000,3200000], hits, 2)))

    def test_keep_classes_and_individuals_separate(self):
        stamps = [0, 500000]
        hits = [hit(i, label, x) for i in range(2) for label, x in
                (("truck", .1), ("car", .1), ("car", .6), ("traffic light", .3))]
        rows = list(build_tracks(stamps,hits,2))
        self.assertEqual(len({r[0] for r in rows}), 3)
        self.assertEqual({r[2] for r in rows}, {"truck","car"})
        # Two equally plausible successors should end the old track.
        self.assertFalse(list(build_tracks(stamps, [hit(0,"car",.3), hit(1,"car",.28), hit(1,"car",.32)], 2)))

    def test_fast_pedestrian_needs_support_in_a_third_frame(self):
        stamps = [0,500000,1000000]
        hits = [hit(i,"pedestrian",x,.025) for i,x in enumerate((.1,.14,.18))]
        self.assertFalse(list(build_tracks(stamps,hits[:2],2)))
        rows = list(build_tracks(stamps,hits,2))
        self.assertEqual([r[:4] for r in rows], [(1,i,"pedestrian",0) for i in range(3)])
        self.assertFalse(list(build_tracks(stamps,hits[:2]+[hit(2,"car",.18,.025)],2)))

    def test_review_filters_upgrade_and_invalidation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root/"prq"
            inputs.mkdir()
            path = inputs/"road.parquet"
            out = BytesIO()
            Image.new("RGB",(50,40)).save(out,"JPEG")
            pq.write_table(pa.table({"timestamp_secondsHi":[0]*4, "timestamp_seconds":[0,0,1,1],
                                     "timestamp_nanoseconds":[0,500000000,0,500000000], "data":[out.getvalue()]*4}),path)
            store = Store(root/"index", inputs)
            row = dict(path=path.name,size=path.stat().st_size,modified=path.stat().st_mtime_ns,fps=2.,
                       duration=2.,model="test",shard="original",frame_count=4,vector_bytes=0,thumbnail_bytes=0,proxy_bytes=0)
            boxes = [(i,l,.64,*xy) for i,l,*xy in (hit(0,"car",.22),hit(1,"car",.22),hit(3,"car",.22))]
            store.publish(row,[0,500000,1000000,1500000],boxes)
            with TestClient(create_app(store,Mock()),base_url="http://127.0.0.1") as client:
                def query(**filters):
                    return client.get("/api/review/frames", params={"model":"tracks", **filters})
                response = query(track_source="estimated",label="car").json()
                self.assertEqual(response["total"], 1)
                frame = response["items"][0]
                self.assertEqual((frame["ordinal"],frame["boxes"]), (2,[]))
                track = frame["tracks"][0]
                self.assertTrue(track["estimated"])
                filters = dict(video_id=frame["video_id"],track_id=track["id"],track_run=track["run"])
                self.assertEqual(query(**filters).json()["total"],4)
                self.assertEqual(query(track_source="observed").json()["total"],3)
                self.assertEqual(query(label="truck").json()["total"],0)
                self.assertEqual(client.get("/api/review/options").json()["reviewed"],0)
                self.assertEqual(query(**dict(filters,track_run="stale")).status_code,409)
                store = Store(root/"index", inputs)
                self.assertEqual(query(**filters).json()["total"],4)
                # Reopen an older index with changed detections and no stored tracking run.
                with store.connect() as db:
                    db.execute("DELETE FROM object_track_runs WHERE video_id=?", (frame["video_id"],))
                    db.execute("DELETE FROM detections WHERE video_id=? AND ordinal=0", (frame["video_id"],))
                self.assertEqual(query().json()["total"],0)
                Store(root/"index", inputs)
                self.assertEqual(query(**filters).status_code,409)
                self.assertEqual(query(track_source="estimated").json()["total"],0)
