from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from drivesearch.camera_reader import CameraFrame, CameraReader

candidates = [
    Path("data/prq/20250910_050847_split-008_cam2.parquet"),
    Path("data/prq/20250910_050847_split-008_cam.parquet"),
]
PARQUET_PATH = next((p for p in candidates if p.exists()), candidates[0])


class CameraReaderTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not PARQUET_PATH.exists():
            raise unittest.SkipTest(f"Camera parquet file not found at {PARQUET_PATH}")
        cls.reader = CameraReader(PARQUET_PATH)

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()

    def test_metadata(self):
        self.assertEqual(len(self.reader), 2401)
        self.assertEqual(self.reader.num_frames, 2401)
        self.assertAlmostEqual(self.reader.fps, 40.0, delta=0.1)
        self.assertAlmostEqual(self.reader.duration, 60.0, delta=0.1)
        self.assertTrue(self.reader.width > 1000)
        self.assertTrue(self.reader.height > 500)
        self.assertEqual(self.reader.image_size, (self.reader.width, self.reader.height))

        # Datetime checks
        self.assertEqual(self.reader.start_time.year, 2025)
        self.assertEqual(self.reader.start_time.month, 9)
        self.assertEqual(self.reader.start_time.day, 10)
        self.assertTrue(self.reader.end_time > self.reader.start_time)

    def test_random_access_and_indexing(self):
        # Frame 0
        frame0 = self.reader[0]
        self.assertIsInstance(frame0, CameraFrame)
        self.assertEqual(frame0.index, 0)
        self.assertAlmostEqual(frame0.relative_time, 0.0)
        self.assertTrue(len(frame0.data) > 100_000)

        # Negative indexing (last frame)
        last_frame = self.reader[-1]
        self.assertEqual(last_frame.index, 2400)
        self.assertAlmostEqual(last_frame.relative_time, 60.0, delta=0.1)

        # Slicing
        slice_frames = self.reader[100:105]
        self.assertEqual(len(slice_frames), 5)
        self.assertEqual([f.index for f in slice_frames], [100, 101, 102, 103, 104])

        # Out of bounds
        with self.assertRaises(IndexError):
            _ = self.reader[2401]
        with self.assertRaises(IndexError):
            _ = self.reader[-2402]

    def test_frame_decoding_and_saving(self):
        frame = self.reader[50]

        # PIL Image decoding
        img = frame.to_image()
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(img.size, (self.reader.width, self.reader.height))
        self.assertEqual(img.mode, "RGB")

        # Downscaled decoding
        thumb = frame.to_image(max_dim=384)
        self.assertLessEqual(max(thumb.size), 384)

        # NumPy decoding
        arr_rgb = frame.to_numpy(rgb=True)
        self.assertIsInstance(arr_rgb, np.ndarray)
        self.assertEqual(arr_rgb.shape, (self.reader.height, self.reader.width, 3))
        self.assertEqual(arr_rgb.dtype, np.uint8)

        arr_bgr = frame.to_numpy(rgb=False)
        self.assertEqual(arr_bgr.shape, (self.reader.height, self.reader.width, 3))
        # Red and Blue channels should be swapped between RGB and BGR
        np.testing.assert_array_equal(arr_rgb[:, :, 0], arr_bgr[:, :, 2])

        # Test saving frame to disk
        with tempfile.TemporaryDirectory() as tmpdir:
            jpg_path = Path(tmpdir) / "frame.jpg"
            saved_jpg = frame.save(jpg_path)
            self.assertTrue(saved_jpg.exists())
            self.assertEqual(saved_jpg.read_bytes(), frame.data)

            png_path = Path(tmpdir) / "frame.png"
            saved_png = frame.save(png_path)
            self.assertTrue(saved_png.exists())
            self.assertTrue(saved_png.stat().st_size > 0)

    def test_timestamp_seeking(self):
        # Seek 10.0 seconds into the recording
        idx_10s = self.reader.find_nearest_index(10.0, relative=True)
        # At 40 FPS, 10 seconds is ~400 frames
        self.assertAlmostEqual(idx_10s, 400, delta=2)

        frame = self.reader.get_frame_at_time(10.0, relative=True)
        self.assertEqual(frame.index, idx_10s)
        self.assertAlmostEqual(frame.relative_time, 10.0, delta=0.05)

        # Seek by absolute epoch timestamp
        target_epoch = self.reader.timestamps[200]
        found_idx = self.reader.find_nearest_index(target_epoch, relative=False)
        self.assertEqual(found_idx, 200)

    def test_iter_frames_and_fps_sampling(self):
        # Unbounded small range
        frames_list = list(self.reader.iter_frames(start=0, stop=5))
        self.assertEqual(len(frames_list), 5)
        self.assertEqual([f.index for f in frames_list], [0, 1, 2, 3, 4])

        # Sample at 1.0 FPS across the 60s recording (expect ~61 frames)
        sampled = list(self.reader.iter_frames(fps=1.0))
        self.assertAlmostEqual(len(sampled), 61, delta=2)

        # Check that consecutive sampled frames are ~1 second apart
        intervals = [sampled[i + 1].relative_time - sampled[i].relative_time for i in range(len(sampled) - 1)]
        avg_interval = sum(intervals) / len(intervals)
        self.assertAlmostEqual(avg_interval, 1.0, delta=0.05)

    def test_frames_pipeline_compatibility(self):
        # Test generator yielding (timestamp_us, image) for indexer
        pipeline_frames = list(self.reader.frames(fps=2.0, max_dim=384))
        self.assertTrue(len(pipeline_frames) > 100)
        first_stamp, first_img = pipeline_frames[0]
        self.assertIsInstance(first_stamp, int)
        self.assertIsInstance(first_img, Image.Image)
        self.assertLessEqual(max(first_img.size), 384)

    def test_context_manager_and_summary(self):
        with CameraReader(PARQUET_PATH) as r:
            self.assertEqual(len(r), 2401)
            summary = r.summary()
            self.assertIn("Frames:", summary)
            self.assertIn("Resolution:", summary)
            self.assertIn(f"{r.width}x{r.height}", summary)

    def test_error_handling(self):
        with self.assertRaises(FileNotFoundError):
            CameraReader("non_existent_file.parquet")


if __name__ == "__main__":
    unittest.main()
