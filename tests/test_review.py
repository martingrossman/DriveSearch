import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image

from drivesearch.config import DIM, select_source, selected_source
from drivesearch.indexer import discover, index_library
from drivesearch.review import PROMPTS
from drivesearch.store import Store
from drivesearch.web import create_app


def camera(path, color):
    stream = BytesIO()
    Image.new("RGB", (81, 47), color).save(stream, "JPEG")
    jpeg = stream.getvalue()
    pq.write_table(pa.table({"timestamp_secondsHi":[0]*3, "timestamp_seconds":[12]*3,
                             "timestamp_nanoseconds":[0,100000000,575000000], "data":[jpeg]*3}), path)
    return jpeg


class ReviewTest(unittest.TestCase):
    def test_collection_picture_model_filters_and_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp).resolve()
            inputs = data / "prq"
            inputs.mkdir()
            first = camera(inputs/"a.parquet", "red")
            camera(inputs/"b.parquet", "blue")
            (inputs/"ignored.mp4").touch()
            select_source(inputs, data)
            self.assertEqual(selected_source(data), inputs)
            with (patch("drivesearch.store.DATA",data), patch("drivesearch.store.INDEX",data/"index"),
                  patch("drivesearch.store.selected_source",lambda: selected_source(data))):
                store = Store()
            self.assertEqual(store.root, data/"index"/"prq-review")
            self.assertEqual(sorted(discover(store)), ["a.parquet","b.parquet"])
            encoder = Mock(device="cpu")
            encoder.text_batch.side_effect = lambda text: np.ones((len(text),DIM), np.float32)
            encoder.images.side_effect = lambda images: np.ones((len(images),DIM),np.float32)
            detector = Mock(mode="fog")
            detector._predict.side_effect = lambda images, size, conf: [[] for _ in images]
            detector.detect_batch.side_effect = lambda images: [[{"label":"car","confidence":.55,"box":[.1,.2,.3,.4]}],
                                                                 []]
            with patch("drivesearch.indexer.tracked_pairs",return_value=[(575000,625000,.2,.6,.3,.6,"taillight")]):
                status = index_library(store,encoder,2,8,detector=detector)
                self.assertEqual((status["indexed"], status["recordings_verified"], status["errors"]), (2,2,[]))
                self.assertEqual(index_library(store,encoder,2,8,detector=detector)["skipped"],2)
            with TestClient(create_app(store,encoder), base_url="http://127.0.0.1") as c:
                self.assertEqual(c.get("/review").status_code,200)
                def page(**params):
                    response = c.get("/api/review/frames",params=params)
                    response.raise_for_status()
                    return response.json()
                results = page(model="all",limit=1,offset=1)
                self.assertEqual(results["total"],4)
                frame = results["items"][0]
                self.assertEqual((frame["path"],frame["timestamp_us"]), ("a.parquet",575000))
                self.assertEqual(c.get(frame["picture"]).content, first)
                self.assertEqual(page(model="yolo",label="car",confidence=.6)["total"],0)
                self.assertEqual(page(model="yolo",label="car",video_id=frame["video_id"])["total"],1)
                self.assertEqual(page(model="lamps",label="taillight")["total"],2)
                self.assertEqual(page(model="siglip",label="fog")["total"],4)
                self.assertEqual(len(frame["scores"]),len(PROMPTS))
                row = store.rows()["a.parquet"]
                with store.connect() as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM review_yolo").fetchone()[0],2)
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM review_siglip").fetchone()[0],4*len(PROMPTS))
                # All writes roll back if a source changes during review publication.
                with self.assertRaisesRegex(ValueError, "timestamps disagree"):
                    store.publish({**row,"shard":"new"},[0,500000],[],[],np.ones((2,len(PROMPTS))))
                self.assertEqual(c.get(frame["picture"]).content,first)
                (inputs/"a.parquet").unlink()
                store.prune([row])
                self.assertEqual(c.get(frame["picture"]).status_code,404)
                self.assertEqual(page()["total"],2)
