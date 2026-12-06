import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from drivesearch.review import PROMPTS as SCENE_PROMPTS
from drivesearch.road_verification import (CONE_PROMPTS, VERSION, PROMPTS, RoadVerifier, additional_vehicles,
                                          finalize_boxes, object_region, project, verify_recording)
from drivesearch.store import Store
from test_review import camera


def hit(label, conf, box):
    return {"label": label, "confidence": conf, "box": box}


class RoadVerificationTest(unittest.TestCase):
    def test_remap_mirrored_band_and_require_consensus_without_duplicates(self):
        a = hit("car", .19, [.7, .2, .8, .8])
        b = project(a, (0, 20, 200, 80), (200, 100), mirrored=True)
        self.assertEqual(b["box"], [.2, .32, .3, .68])
        c = dict(b, confidence=.22)
        other = dict(c, box=[.5, .32, .6, .68])
        self.assertEqual(additional_vehicles([], [b, other], [c]), [c])
        self.assertEqual(additional_vehicles([dict(c, label="truck")], [b], [c]), [])
        self.assertEqual(additional_vehicles([], [b], [b]), [])

    def test_object_confirmation_uses_crop_margin_and_matching_location(self):
        im = Image.new("RGB", (100, 100))
        ped = hit("pedestrian", .34, [.42,.4,.58,.6])
        candidates = [(im, ped)] * 4
        encoder, detector = Mock(), Mock()
        prompts = [k for k, strings in PROMPTS.items() for _ in strings]
        scores = np.zeros((4,len(prompts)))
        scores[0, prompts.index("pedestrian")] = .1
        scores[1, prompts.index("post")] = .1
        detector._predict.return_value = [[hit("pedestrian", .4, [.36,.33,.64,.67])],
                                          [hit("pedestrian", .4, [0,0,.2,.3])]]
        with patch("drivesearch.road_verification.cosine", return_value=scores):
            result = RoadVerifier(encoder, detector)._check_objects(candidates)
        self.assertEqual([r[0] for r in result], ["crop supports label", "competing crop label",
                                                  "context confirms label", "unconfirmed crop"])
        self.assertEqual(result[1][1], "post")
        self.assertEqual(object_region((100, 100), [0,0,.1,.2], 3), (0,0,60,60))

    def test_cone_requires_both_crops_to_favor_a_competitor(self):
        labels = [label for label, prompts in CONE_PROMPTS.items() for _ in prompts]
        tight = np.zeros((3, len(labels)))
        wide = tight.copy()
        tight[:, labels.index("vehicle lamp")] = .05
        wide[0, labels.index("traffic cone")] = .02
        wide[1, labels.index("roadside post")] = .04
        wide[2, labels.index("reflection")] = .004
        im = Image.new("RGB", (200, 80))
        candidates = [(im, hit("traffic cone", .52, [.2,.3,.25,.5]))] * 3
        with patch("drivesearch.road_verification.cosine", side_effect=[tight, wide]):
            decisions = RoadVerifier(Mock(), Mock())._check_cones(candidates)
        self.assertEqual([d[:2] for d in decisions], [
            ("crop supports label", "vehicle lamp"), ("competing crop label", "roadside post"),
            ("ambiguous cone retained", "reflection")])

    def test_lamp_conflict_requires_active_pair_in_one_vehicle_and_crop_evidence(self):
        body = (0, "car", .26, .35, .47, .42, .65, "original", None, None)
        cone = (0, "traffic cone", .52, .356, .53, .372, .63, "ambiguous cone retained", "vehicle lamp", -.004)
        pair = (100, 200, .365, .58, .402, .585)
        near = (*cone[:3], .37, .53, .39, .63, *cone[7:])
        strong = (*cone[:7], "crop supports label", "vehicle lamp", .02)
        for rows, stamp, lamps in (([body, cone], 200, [pair]), ([body, cone], 99, [pair]),
                                   ([cone], 100, [pair]), ([body, near], 100, [pair]),
                                   ([body, strong], 100, [pair]), ([body, cone], 100, []),
                                   ([body, cone], 100, [(*pair[:4], .45, .585)])):
            self.assertEqual(finalize_boxes(rows, [stamp], lamps), [r[:7] for r in rows])
        rows = [body, cone]
        self.assertEqual(finalize_boxes(rows, [100], [pair]), [body[:7]])
        self.assertEqual(rows[1][7], "tracked vehicle lamp")

    def test_publish_is_atomic_idempotent_and_reuses_original_detections(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp)/"prq"
            inputs.mkdir()
            path = inputs/"road.parquet"
            camera(path, "red")
            store = Store(Path(tmp)/"index", inputs, review=True)
            row = dict(path=path.name, size=path.stat().st_size, modified=path.stat().st_mtime_ns,
                       fps=2., model="model", duration=1., shard="shard", frame_count=2, vector_bytes=0,
                       thumbnail_bytes=0, proxy_bytes=0)
            raw = (0, "pedestrian", .3428, .1, .2, .3, .4)
            store.publish(row, [0,575000], [raw], [], np.zeros((2,len(SCENE_PROMPTS))))
            row = store.rows()[path.name]
            verifier = Mock()
            car = hit("car", .2222, [.4,.4,.55,.55])
            def classify(images, original):
                self.assertEqual([o["label"] for o in original[0]], ["pedestrian"])
                return [[(original[0][0], "unconfirmed crop", "post", .001),
                         (car, "vehicle in two views", None, None)], []]
            verifier.batch.side_effect = classify
            with patch.object(store, "rebuild_encounters", side_effect=sqlite3.OperationalError("abort")):
                with self.assertRaisesRegex(sqlite3.OperationalError, "abort"):
                    verify_recording(store,row,verifier,2,Mock())
            with store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM review_verification").fetchone()[0],0)
                self.assertEqual(db.execute("SELECT label FROM detections").fetchone()[0],"pedestrian")
            self.assertTrue(verify_recording(store,row,verifier,2,Mock()))
            self.assertFalse(verify_recording(store,row,verifier,2,Mock()))
            with patch("drivesearch.road_verification.VERSION", VERSION + 1):
                self.assertTrue(verify_recording(store,row,verifier,2,Mock()))
            with store.connect() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM review_box_evidence").fetchone()[0],2)
                self.assertEqual(tuple(db.execute("SELECT label,confidence FROM detections").fetchone()),("car",.2222))
                self.assertTrue(db.execute("SELECT 1 FROM vehicle_encounters").fetchone())
