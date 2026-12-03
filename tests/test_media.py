import subprocess
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg

from drivesearch.media import frames, make_proxy, probe


class MediaTest(unittest.TestCase):
    def test_frame_timestamps_and_browser_proxy(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.webm"
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "testsrc2=size=128x72:rate=25", "-t", "2.4", "-c:v", "libvpx", str(source)],
                check=True,
            )
            media = probe(source)
            self.assertFalse(media.direct)
            self.assertAlmostEqual(media.duration, 2.4, places=2)
            samples = list(frames(source, media, fps=1))
            self.assertEqual([stamp for stamp, _ in samples], [0, 1_000_000, 2_000_000])
            self.assertEqual(samples[0][1].size, (128, 72))
            self.assertEqual(len(list(frames(source, media, fps=2))), 5)
            output = source.with_suffix(".mp4")
            make_proxy(source, media, output)
            proxy = probe(output)
            self.assertTrue(proxy.direct)
            self.assertAlmostEqual(proxy.duration, media.duration, places=1)
