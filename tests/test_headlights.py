import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from drivesearch.headlights import locally_bright, tracked_pairs
from drivesearch.media import Media
from drivesearch.search import evidence_groups
from drivesearch.store import Store


class HeadlightTest(unittest.TestCase):
    def test_motion_needs_four_frames_and_resets_at_a_capture_gap(self):
        stamps = [0, 100000, 200000, 300000, 900000, 1000000, 1100000, 1200000]
        captures = []
        for i, stamp in enumerate(stamps):
            image = Image.new("RGB", (1024, 240))
            draw = ImageDraw.Draw(image)
            for x in [430 + i, 455 + i]:
                draw.ellipse((x-3, 117, x+3, 123), fill="white")
            captures.append((stamp, image))
        with patch("drivesearch.headlights.frames", return_value=captures):
            pairs = list(tracked_pairs(Path("camera"), Media(1.25, 0, True)))
        self.assertEqual([(p[0], p[1]) for p in pairs], [(300000, 400000), (1200000, 1250000)])
        np.testing.assert_allclose(pairs[0][2:6], [433/1024, .5, 458/1024, .5], atol=1e-5)
        self.assertEqual(pairs[0][6], "headlight")

    def test_dim_red_pair_and_white_local_contrast(self):
        image = Image.new("RGB", (1024, 240))
        draw = ImageDraw.Draw(image)
        for x in (480, 505):
            draw.ellipse((x-3, 117, x+3, 123), fill=(90, 12, 8))
        captures = [(i*100000, image) for i in range(4)]
        with patch("drivesearch.headlights.frames", return_value=captures):
            pairs = list(tracked_pairs(Path("camera"), Media(.4, 0, True)))
        self.assertEqual([p[6] for p in pairs], ["taillight"])
        coords = np.array([480., 120., 505., 120.])
        for ambient, expected in ((20, True), (215, False)):
            gray = np.full((240, 1024), ambient, np.uint8)
            for x in (480, 505):
                gray[117:124, x-3:x+4] = 245
            self.assertEqual(locally_bright(coords, gray), expected)

    def test_cues_gate_car_alternative_preserve_conjunction_and_follow_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "index", Path(tmp) / "videos")
            row = dict(path="drive.mp4", size=0, modified=0, fps=10, model="fixture",
                       shard="first", duration=.5, frame_count=4, vector_bytes=0,
                       thumbnail_bytes=0, proxy_bytes=0)
            stamps = [0, 100000, 210000, 400000]
            direct = [(0,"car",.8,0,0,.2,.3), (2,"pedestrian",.7,.1,.2,.3,.4)]
            lamp = (.42,.5,.46,.51)
            store.publish(row, stamps, direct, [(100000,200000,*lamp), (200000,300000,*lamp)])
            row = store.rows()["drive.mp4"]
            with store.connect() as db:
                def groups(labels, headlights=False, likely=False):
                    return dict(evidence_groups(store, row, labels, headlights, likely, db))
                self.assertEqual(groups(["car"]), {"objects": {0}})
                self.assertEqual(groups(["car"], likely=True), {"objects": {0}, "likely_vehicle": {1,2}})
                self.assertEqual(groups(["car","pedestrian"], likely=True)["likely_vehicle"], {2})
                self.assertEqual(groups([], headlights=True), {"headlights": {1,2}})
                self.assertEqual(store.headlight_window(row["id"], "first", 300000, 400000, db), [])
            store.publish({**row, "shard":"second"}, stamps, direct)
            self.assertFalse(store.headlights_indexed("first"))
            with store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM headlight_pairs").fetchone()[0], 0)

    def test_both_lamp_types_are_stored_and_filtered_by_capture_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "index", Path(tmp) / "videos")
            row = dict(path="drive.mp4", size=0, modified=0, fps=10, model="fixture",
                       shard="first", duration=.3, frame_count=3, vector_bytes=0,
                       thumbnail_bytes=0, proxy_bytes=0)
            center = (.42, .5, .46, .51)
            pairs = [(0, 100000, *center, "headlight"), (100000, 200000, *center, "taillight")]
            store.publish(row, [0, 100000, 200000], [], iter(pairs))
            row = store.rows()["drive.mp4"]
            with store.connect() as db:
                self.assertEqual(store.headlight_ordinals(row, db, "taillight"), {1})
                self.assertEqual(store.headlight_ordinals(row, db, "all"), {0, 1})
                result = store.headlight_window(row["id"], "first", 100000, 200000, db, "all")
                self.assertEqual([p["kind"] for p in result], ["taillight"])
