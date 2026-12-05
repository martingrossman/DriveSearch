import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from drivesearch.media import frames, make_proxy, probe


class CameraParquetTest(unittest.TestCase):
    def recording(self, directory, timestamps_us, bad_image=None):
        path = Path(directory) / "camera.parquet"
        # Deliberately cross the low seconds word's rollover during the test.
        origin_ns = (2**32 - 1) * 10**9 + 950_000_004
        records = {name: [] for name in ("timestamp_nanoseconds", "timestamp_seconds",
                                          "timestamp_secondsHi", "data")}
        for i, stamp in enumerate(timestamps_us):
            seconds, nanos = divmod(origin_ns + stamp * 1000, 10**9)
            records["timestamp_nanoseconds"].append(nanos)
            records["timestamp_seconds"].append(seconds % 2**32)
            records["timestamp_secondsHi"].append(seconds >> 32)
            with BytesIO() as buf:
                Image.new("RGB", (81, 47), (i * 15, 20, 40)).save(buf, "JPEG")
                records["data"].append(b"broken" if i == bad_image else buf.getvalue())
        schema = pa.schema([(name, pa.uint32() if name != "data" else pa.binary()) for name in records])
        pq.write_table(pa.table(records, schema=schema), path, row_group_size=2)
        return path

    def test_samples_and_playback_preserve_irregular_camera_clock(self):
        stamps = [0, 40_000, 90_000, 140_000, 190_000, 1_050_000, 1_150_000, 1_240_000]
        with tempfile.TemporaryDirectory() as temporary:
            path = self.recording(temporary, stamps)
            media = probe(path)
            self.assertAlmostEqual(media.duration, 1.29)
            samples = list(frames(path, media, 2))
            self.assertEqual([s for s, _ in samples], [0, 1_050_000])
            self.assertEqual(samples[0][1].size, (81, 47))
            proxy = path.with_suffix(".mp4")
            make_proxy(path, media, proxy)
            self.assertTrue(probe(proxy).direct)
            with av.open(str(proxy)) as video:
                decoded = list(video.decode(video=0))
                self.assertEqual([round(float(f.pts * f.time_base) * 1e6) for f in decoded], stamps)
                self.assertAlmostEqual(video.duration / av.time_base, media.duration, places=4)
                self.assertEqual(decoded[0].width % 2, 0)
                self.assertEqual(decoded[0].height % 2, 0)

    def test_empty_invalid_clock_and_corrupt_jpeg(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "no frames"):
                probe(self.recording(temporary, []))
            with self.assertRaisesRegex(ValueError, "timestamps must increase"):
                probe(self.recording(temporary, [0, 50_000, 25_000]))
            path = self.recording(temporary, [0], bad_image=0)
            media = probe(path)
            self.assertEqual(media.duration, 1.0)
            with self.assertRaisesRegex(ValueError, "Invalid camera JPEG"):
                list(frames(path, media, 1))
