import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from drivesearch.box_classifier import consensus, crop_window
from drivesearch.detector_comparison import compare, evaluate, summarize
from drivesearch.media import make_proxy, probe
from drivesearch.review import save_decision
from drivesearch.store import Store
from drivesearch.web import BoxDecision, create_app
from test_review import camera


class ComparisonTest(unittest.TestCase):
    def test_require_margin_and_agreement(self):
        self.assertEqual(consensus("bus", [.1,.2,.1], [.12,.2,.11]), "truck")
        self.assertEqual(consensus("bus", [.1,.2,.1], [.196,.2,.11]), "bus")
        self.assertEqual(consensus("bus", [.1,.2,.1], [.21,.2,.11]), "bus")
        self.assertEqual(consensus("bus", [.1,.2,.3], [.1,.15,.3]), "bus")
        self.assertEqual(consensus("traffic cone", [.1,.2,.15], [.2,.3,.11]), "traffic pole")

    def test_crop_includes_wide_and_border_boxes(self):
        self.assertEqual(crop_window((1000, 100), [0,0,.8,1], 1.3), (0,0,1000,100))
        self.assertEqual(crop_window((1000, 100), [.99,.98,1,1], 1.3), (987,87,1000,100))

    def test_scoring_excludes_pending_and_preserves_a_drive_split(self):
        class LampClassifier:
            def classify(self, label, images, boxes):
                return ["vehicle lamp"] * len(images)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = Store(root / "index", root / "prq")
            development = store.videos / "a.parquet"
            camera(development, "red")
            other = store.videos / "b.mp4"
            recording = root / "b.parquet"
            camera(recording, "blue")
            make_proxy(recording, probe(recording), other)

            for recording, decisions in [
                (development, [(1, "relabeled", "headlight")]),
                (other, [(1, "correct", None), (1, "pending", None), (2, "false_positive", None)]),
            ]:
                info = recording.stat()
                row = dict(path=recording.name, size=info.st_size, modified=info.st_mtime_ns,
                           fps=10, model="test", duration=1, shard=recording.stem, frame_count=3,
                           vector_bytes=0, thumbnail_bytes=0, proxy_bytes=0)
                boxes = [(ordinal, "traffic cone", .4, .1 * (i + 1), .2, .55, .6)
                         for i, (ordinal, _, _) in enumerate(decisions)]
                store.publish(row, [0, 100000, 575000], boxes)
                video_id = store.rows()[recording.name]["id"]
                for (ordinal, status, corrected), (_, label, _, *box) in zip(decisions, boxes, strict=True):
                    if status != "pending":
                        save_decision(store, video_id, row["shard"], ordinal, BoxDecision(
                            label=label, box=box, revision=0, status=status, corrected_label=corrected))

            classifier = LampClassifier()
            for pending, total in ((False, 3), (True, 4)):
                with store.connect() as db:
                    rows = evaluate(store, db, classifier, {development.name}, pending)
                self.assertEqual(len(rows), total)
                self.assertEqual({row["timestamp_us"] for row in rows}, {100000, 575000})
                result = summarize(rows)
                self.assertEqual(result["Development", "traffic cone"]["fixed"], 1)
                self.assertEqual(result["Other recordings", "traffic cone"],
                                 dict(reviewed=2, baseline=1, candidate=0, fixed=0, lost=1))

            encoder = Mock(device="cpu")
            with (patch("drivesearch.detector_comparison.Store", return_value=store),
                  patch("drivesearch.encoder.Encoder", return_value=encoder),
                  patch("drivesearch.detector_comparison.BoxClassifier", return_value=classifier),
                  redirect_stdout(StringIO())):
                compare("cpu", {development.name}, include_pending=False)
            with TestClient(create_app(store, encoder), base_url="http://127.0.0.1") as client:
                self.assertTrue(client.get("/api/review/options").json()["comparison_available"])
                report = client.get("/review/comparison")
                self.assertEqual(report.status_code, 200)
                self.assertIn("Detector comparison", report.text)
