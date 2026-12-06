import sqlite3
import unittest
from io import BytesIO

from PIL import Image

from drivesearch.box_classifier import consensus, crop_window
from drivesearch.detector_comparison import evaluate, summarize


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
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE videos(path);
            INSERT INTO videos VALUES ('a'),('b');
            CREATE TABLE review_predictions(video_id,ordinal,path,timestamp_us,label,confidence,x1,y1,x2,y2,status,corrected_label,shard);
            CREATE TABLE review_images(video_id,ordinal,jpeg);
        """)
        photo = BytesIO()
        Image.new("RGB", (50,20)).save(photo, "JPEG")
        for i, (path, status, human) in enumerate([("a","relabeled","headlight"), ("b","correct",None),
                                                  ("b","pending",None), ("b","false_positive",None)]):
            db.execute("INSERT INTO review_predictions VALUES (?,0,?,0,'traffic cone',.4,.2,.2,.4,.6,?,?,'sample-shard')",
                       (i, path, status, human))
            db.execute("INSERT INTO review_images VALUES (?,0,?)", (i, photo.getvalue()))

        class LampClassifier:
            def classify(self, label, images, boxes):
                return ["vehicle lamp"] * len(images)

        for pending, total in ((False,3),(True,4)):
            rows = evaluate(db, LampClassifier(), {"a"}, pending)
            self.assertEqual(len(rows), total)
            result = summarize(rows)
            self.assertEqual(result["Development","traffic cone"]["fixed"], 1)
            self.assertEqual(result["Other recordings","traffic cone"],
                             dict(reviewed=2,baseline=1,candidate=0,fixed=0,lost=1))
