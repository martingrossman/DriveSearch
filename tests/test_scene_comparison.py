import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from drivesearch.config import select_source, selected_source
from drivesearch.scene_comparison import compare, samples
from drivesearch.store import Store
from drivesearch.web import create_app
from test_review import camera


class SceneComparisonTest(unittest.TestCase):
    def test_single_file_comparison_uses_selected_recording_and_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary).resolve() / "data"
            default_file = data / "videos" / "default.parquet"
            selected_file = data / "prq" / "selected.parquet"
            for filename, color in ((default_file, "blue"), (selected_file, "red")):
                filename.parent.mkdir(parents=True, exist_ok=True)
                camera(filename, color)

            naflex = data / "experiments" / "naflex-model"
            blip = data / "experiments" / "blip-model"
            for weights in (naflex / "model.safetensors", blip / "pytorch_model.bin"):
                weights.parent.mkdir(parents=True, exist_ok=True)
                weights.touch()

            encoder = Mock(device="cpu", text_batch=Mock(return_value=np.array([[1, 0]], dtype=np.float32)))

            def image_scores(images):
                red, _, blue = images[0].getpixel((0, 0))
                self.assertGreater(red, blue)
                return np.array([[1, 0]], dtype=np.float32)

            encoder.images.side_effect = image_scores
            matcher = Mock(scores=Mock(return_value=np.array([.25])))
            with (patch("drivesearch.store.DATA", data),
                  patch("drivesearch.store.VIDEOS", default_file.parent),
                  patch("drivesearch.store.INDEX", data / "index"),
                  patch("drivesearch.store.selected_source", lambda: selected_source(data)),
                  patch("drivesearch.scene_comparison.DIRECTORY", naflex),
                  patch("drivesearch.scene_comparison.BLIP_DIR", blip),
                  patch("drivesearch.scene_comparison.Encoder", return_value=encoder),
                  patch("drivesearch.scene_comparison.BlipMatcher", return_value=matcher)):
                for selection, filename in ((None, default_file), (selected_file, selected_file)):
                    select_source(selection, data)
                    store = Store()
                    source = filename.stat()
                    store.publish(dict(path=filename.relative_to(store.videos).as_posix(), size=source.st_size,
                                       modified=source.st_mtime_ns, fps=2., model="test", duration=1.,
                                       shard=filename.stem, frame_count=2, vector_bytes=0, thumbnail_bytes=0,
                                       proxy_bytes=0), [0, 575000])

                with redirect_stdout(StringIO()):
                    compare("cpu", ["road"], 1, set(), judgments={"prq/selected.parquet": {"575000": {"road": True}}})

                self.assertEqual(encoder.images.call_count, 2)
                with TestClient(create_app(store, encoder), base_url="http://127.0.0.1") as client:
                    self.assertTrue(client.get("/api/review/options").json()["scene_comparison_available"])
                    report = client.get("/review/scene-comparison")
                    report.raise_for_status()
                    self.assertIn("prq/selected.parquet · 0.575 s", report.text)
                    self.assertNotIn("default.parquet", report.text)

                stat = selected_file.stat()
                os.utime(selected_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                self.assertEqual(list(samples(store, 1, set())), [])
