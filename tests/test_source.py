import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from drivesearch.config import select_source, selected_source
from drivesearch.indexer import discover
from drivesearch.store import Store
from drivesearch.web import create_app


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

    def test_browser_status_describes_active_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary).resolve()
            data = project / "data"
            videos = data / "videos"
            camera = data / "prq" / "camera.parquet"
            camera.parent.mkdir(parents=True)
            camera.touch()

            with (patch("drivesearch.store.DATA", data),
                  patch("drivesearch.store.VIDEOS", videos),
                  patch("drivesearch.store.INDEX", data / "index"),
                  patch("drivesearch.store.selected_source", lambda: selected_source(data))):
                cases = [
                    (None, project, "data/videos/", None),
                    (camera.parent, project, "data/prq/", None),
                    (camera, project, "data/prq/camera.parquet", "prq/camera.parquet"),
                    (None, project / "different-project", videos.as_posix() + "/", None),
                ]
                for selection, root, label, source_file in cases:
                    with self.subTest(label=label), patch("drivesearch.web.ROOT", root):
                        select_source(selection, data)
                        with TestClient(create_app(Store(), Mock(device="cpu")), base_url="http://127.0.0.1") as client:
                            response = client.get("/api/status")
                            response.raise_for_status()
                            status = response.json()
                            self.assertEqual(status["index_source"], label)
                            self.assertEqual(status["source_file"], source_file)
                            self.assertTrue(status["review_collection"])
