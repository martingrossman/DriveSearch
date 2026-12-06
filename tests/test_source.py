import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from drivesearch.config import select_source, selected_source
from drivesearch.indexer import discover
from drivesearch.store import Store


class SourceTest(unittest.TestCase):
    def test_select_switch_and_reopen_single_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary).resolve()
            clips = data / "videos"
            clips.mkdir()
            (clips / "drive.mp4").touch()
            camera = data / "prq" / "camera.parquet"
            camera.parent.mkdir()
            camera.touch()
            other = camera.with_name("other.parquet")
            other.touch()

            with (patch("drivesearch.store.DATA", data),
                  patch("drivesearch.store.VIDEOS", clips),
                  patch("drivesearch.store.INDEX", data / "index"),
                  patch("drivesearch.store.selected_source", lambda: selected_source(data))):
                video_store = Store()
                select_source(camera, data)
                camera_store = Store()
                self.assertEqual(discover(camera_store), {"prq/camera.parquet": camera})
                self.assertNotEqual(camera_store.root, video_store.root)
                self.assertTrue(video_store.database.exists())
                select_source(other, data)
                self.assertNotEqual(Store().root, camera_store.root)
                select_source(camera, data)
                self.assertEqual(Store().root, camera_store.root)
                camera.unlink()
                with self.assertRaisesRegex(ValueError, "missing or moved"):
                    discover(Store())
                select_source(None, data)
                self.assertEqual(Store().root, video_store.root)
                self.assertEqual(discover(Store()), {"drive.mp4": clips / "drive.mp4"})

    def test_reject_outside_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            data = base / "data"
            data.mkdir()
            outside = base / "camera.parquet"
            outside.touch()
            with self.assertRaisesRegex(ValueError, "inside"):
                select_source(outside, data)
            self.assertIsNone(selected_source(data))
