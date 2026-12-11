import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import imageio_ffmpeg
import numpy as np
from PIL import Image

from drivesearch.config import DIM
from drivesearch.detector import Detector, combine_detections
from drivesearch.indexer import index_library
from drivesearch.media import frames
from drivesearch.store import Store


class DetectorTest(unittest.TestCase):
    def test_merge_prefers_confidence_and_preserves_distinct_cars_and_labels(self):
        left = {"label": "car", "confidence": 0.6, "box": [0.1, 0.2, 0.3, 0.5]}
        stronger = dict(left, confidence=0.8, box=[0.11, 0.2, 0.3, 0.5])
        right = dict(left, box=[0.31, 0.2, 0.5, 0.5])
        bicycle = dict(left, label="bicycle")
        for original, enhanced in (([left, right], [stronger, bicycle]), ([stronger, bicycle], [left, right])):
            self.assertCountEqual(combine_detections(original, enhanced), [stronger, right, bicycle])

    def test_fog_enhances_copies_in_order_and_runs_both_resolutions(self):
        images = [Image.new("RGB", (48, 40), (30 + i, 30 + i, 30 + i)) for i in range(10)]
        pixels = [image.tobytes() for image in images]
        detector = Detector("cpu", mode="fog")
        sizes = []

        def predict(batch, size, conf):
            sizes.append((size, len(batch), conf))
            if size == 640:
                self.assertEqual(batch, images)
            else:
                self.assertTrue(all(image.tobytes() not in pixels for image in batch))
            return [[] for _ in batch]

        with patch.object(detector, "_load"), patch.object(detector, "_predict", side_effect=predict):
            self.assertEqual(detector.detect_batch(images), [[] for _ in images])
        self.assertEqual(sizes, [(640, 10, .2), (1280, 8, .2), (1280, 2, .2)])
        self.assertEqual([image.tobytes() for image in images], pixels)

    def test_legacy_single_pass_index_upgrades_then_skips_and_can_switch_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "index", Path(tmp) / "videos")
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "color=black:s=64x48:r=1", "-frames:v", "1", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", str(store.videos / "drive.mp4")],
                check=True,
            )
            encoder = Mock(device="cpu")
            encoder.images.return_value = np.ones((1, DIM), dtype=np.float32)
            with (patch("drivesearch.indexer.frames", wraps=frames) as sample,
                  patch("drivesearch.indexer.tracked_pairs", return_value=[]),
                  patch.object(Detector, "_load"),
                  patch.object(Detector, "_predict", side_effect=lambda images, size, conf: [[] for _ in images])):
                def index(mode=None):
                    return index_library(store, encoder, 10, 8, detector_mode=mode)

                self.assertEqual(index()["indexed"], 1)
                shard = store.rows()["drive.mp4"]["shard"]
                (store.shards / shard / "detector-mode").unlink()
                self.assertEqual(index()["skipped"], 1)
                self.assertEqual(index("fog")["indexed"], 1)
                self.assertEqual(sample.call_args.kwargs["max_video_side"], 1280)
                self.assertEqual(index()["skipped"], 1)
                self.assertEqual(index("single")["indexed"], 1)
                self.assertEqual(sample.call_args.kwargs["max_video_side"], 384)
