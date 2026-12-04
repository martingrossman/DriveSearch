from __future__ import annotations

import argparse
import bisect
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import math
from pathlib import Path
import subprocess
import sys
from typing import Iterator

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover
    imageio_ffmpeg = None


@dataclass
class CameraFrame:
    """A single decoded camera frame with timestamp and image data."""

    index: int
    timestamp: float           # UNIX epoch in seconds (float with nanosecond precision)
    timestamp_ns: int          # Exact UNIX epoch in nanoseconds
    data: bytes                # Raw JPEG binary payload
    relative_time: float = 0.0 # Elapsed seconds since the first frame in recording

    _image: Image.Image | None = field(default=None, repr=False, compare=False)
    _array: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def timestamp_us(self) -> int:
        """Microseconds since UNIX epoch (compatible with DriveSearch indexer)."""
        return self.timestamp_ns // 1_000

    @property
    def datetime(self) -> datetime:
        """UTC datetime of frame capture."""
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc)

    def to_image(self, max_dim: int | None = None) -> Image.Image:
        """
        Decode and return a PIL RGB Image.

        Args:
            max_dim: Optional maximum bounding box dimension (width or height).
                     If specified and the image exceeds this size, it is scaled down.
        """
        if self._image is None:
            img = Image.open(io.BytesIO(self.data))
            img.load()
            self._image = img

        if max_dim is not None:
            w, h = self._image.size
            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                new_w = max(1, round(w * scale))
                new_h = max(1, round(h * scale))
                return self._image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        return self._image

    def to_numpy(self, rgb: bool = True) -> np.ndarray:
        """
        Decode and return a uint8 NumPy array of shape (H, W, 3).

        Args:
            rgb: If True (default), returns RGB format. If False, returns BGR (OpenCV format).
        """
        if self._array is None:
            if cv2 is not None:
                buf = np.frombuffer(self.data, dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if rgb:
                    self._array = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                else:
                    return bgr
            else:
                self._array = np.array(self.to_image().convert("RGB"))

        if not rgb:
            return cv2.cvtColor(self._array, cv2.COLOR_RGB2BGR) if cv2 is not None else self._array[:, :, ::-1]
        return self._array

    def save(self, path: str | Path) -> Path:
        """
        Save frame to disk.

        If saving to a `.jpg` or `.jpeg` file, writes the raw encoded JPEG bytes
        directly without re-encoding to preserve 100% quality and maximize speed.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in {".jpg", ".jpeg"}:
            p.write_bytes(self.data)
        else:
            self.to_image().save(p)
        return p

    def __repr__(self) -> str:
        dt_str = self.datetime.strftime("%Y-%m-%d %H:%M:%S.%f")
        return (
            f"CameraFrame(index={self.index}, time='{dt_str}', "
            f"rel={self.relative_time:.3f}s, bytes={len(self.data)})"
        )


class CameraReader:
    """
    High-performance reader for camera stream parquet files.

    Provides fast metadata discovery, random access frame seeking with row group caching,
    memory-efficient streaming, timestamp search, and video export.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Parquet file not found: {self.path}")

        self._pf = pq.ParquetFile(str(self.path))
        self._validate_schema()

        # Cumulative row counts per row group for O(log RG) random access
        self._rg_counts = [self._pf.metadata.row_group(i).num_rows for i in range(self._pf.num_row_groups)]
        self._cum_offsets = [0]
        for count in self._rg_counts:
            self._cum_offsets.append(self._cum_offsets[-1] + count)
        self._total_rows = self._cum_offsets[-1]

        # Row group cache for single-frame and sequential random reads
        self._cached_rg_idx: int | None = None
        self._cached_rg_table: pq.Table | None = None

        # Preloaded timestamp index (reads <2ms for thousands of frames)
        self._timestamps: list[float] = []
        self._timestamps_ns: list[int] = []
        self._load_timestamps()

        # Dimensions lazily probed from first frame header
        self._image_size: tuple[int, int] | None = None

    def _validate_schema(self) -> None:
        schema = self._pf.schema_arrow
        required = {"data", "timestamp_seconds", "timestamp_nanoseconds"}
        missing = required - set(schema.names)
        if missing:
            raise ValueError(f"Parquet file {self.path.name} is missing required columns: {missing}")

    def _load_timestamps(self) -> None:
        columns = ["timestamp_seconds", "timestamp_nanoseconds"]
        has_hi = "timestamp_secondsHi" in self._pf.schema_arrow.names
        if has_hi:
            columns.append("timestamp_secondsHi")

        table = self._pf.read(columns=columns)
        sec = table["timestamp_seconds"].to_pylist()
        nsec = table["timestamp_nanoseconds"].to_pylist()
        sec_hi = table["timestamp_secondsHi"].to_pylist() if has_hi else [0] * len(sec)

        ts_ns = []
        ts_sec = []
        for h, s, ns in zip(sec_hi, sec, nsec):
            total_sec = (h << 32) | s
            ns_val = total_sec * 1_000_000_000 + ns
            ts_ns.append(ns_val)
            ts_sec.append(ns_val * 1e-9)

        self._timestamps_ns = ts_ns
        self._timestamps = ts_sec

    @property
    def num_frames(self) -> int:
        """Total number of frames in the parquet recording."""
        return self._total_rows

    def __len__(self) -> int:
        return self._total_rows

    @property
    def timestamps(self) -> list[float]:
        """List of float UNIX epoch timestamps (seconds) for every frame."""
        return self._timestamps

    @property
    def timestamps_ns(self) -> list[int]:
        """List of integer nanosecond UNIX epoch timestamps for every frame."""
        return self._timestamps_ns

    @property
    def start_time(self) -> datetime:
        """UTC datetime of the first recorded frame."""
        return datetime.fromtimestamp(self._timestamps[0], tz=timezone.utc)

    @property
    def end_time(self) -> datetime:
        """UTC datetime of the last recorded frame."""
        return datetime.fromtimestamp(self._timestamps[-1], tz=timezone.utc)

    @property
    def duration(self) -> float:
        """Total duration of the recording in seconds."""
        if len(self._timestamps) <= 1:
            return 0.0
        return self._timestamps[-1] - self._timestamps[0]

    @property
    def fps(self) -> float:
        """Estimated average capture frame rate."""
        dur = self.duration
        if dur <= 0 or len(self._timestamps) <= 1:
            return 0.0
        return (len(self._timestamps) - 1) / dur

    @property
    def image_size(self) -> tuple[int, int]:
        """(width, height) in pixels probed from the image header."""
        if self._image_size is None:
            if self._total_rows == 0:
                return (0, 0)
            first_frame = self.get_frame(0)
            # PIL parses JPEG header in <0.1ms without decoding pixels
            header_img = Image.open(io.BytesIO(first_frame.data[:4096]))
            self._image_size = header_img.size
        return self._image_size

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return self.image_size[0]

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return self.image_size[1]

    def _locate_row_group(self, index: int) -> tuple[int, int]:
        """Find the row group index and intra-group offset for a frame index."""
        if index < 0 or index >= self._total_rows:
            raise IndexError(f"Frame index {index} out of range (0..{self._total_rows - 1})")
        rg_idx = bisect.bisect_right(self._cum_offsets, index) - 1
        offset = index - self._cum_offsets[rg_idx]
        return rg_idx, offset

    def _get_row_data(self, rg_idx: int, offset: int) -> bytes:
        """Retrieve raw frame bytes using cached row group table."""
        if self._cached_rg_idx != rg_idx:
            self._cached_rg_table = self._pf.read_row_group(rg_idx, columns=["data"])
            self._cached_rg_idx = rg_idx
        return self._cached_rg_table["data"][offset].as_py()

    def get_frame(self, index: int) -> CameraFrame:
        """
        Retrieve a single frame by zero-based index. Supports negative indices.
        """
        if index < 0:
            index = self._total_rows + index
        rg_idx, offset = self._locate_row_group(index)
        data = self._get_row_data(rg_idx, offset)
        ts_ns = self._timestamps_ns[index]
        ts_sec = self._timestamps[index]
        rel_time = ts_sec - self._timestamps[0]
        return CameraFrame(
            index=index,
            timestamp=ts_sec,
            timestamp_ns=ts_ns,
            data=data,
            relative_time=rel_time,
        )

    def __getitem__(self, item: int | slice) -> CameraFrame | list[CameraFrame]:
        if isinstance(item, slice):
            start, stop, step = item.indices(self._total_rows)
            return [self.get_frame(i) for i in range(start, stop, step)]
        return self.get_frame(item)

    def find_nearest_index(self, time_seconds: float, relative: bool = False) -> int:
        """
        Find the frame index closest to the given timestamp using binary search.

        Args:
            time_seconds: Target time.
            relative: If True, time_seconds is elapsed seconds from start (0.0 = first frame).
        """
        if relative:
            target = self._timestamps[0] + time_seconds
        else:
            target = time_seconds

        pos = bisect.bisect_left(self._timestamps, target)
        if pos == 0:
            return 0
        if pos >= len(self._timestamps):
            return len(self._timestamps) - 1

        before = self._timestamps[pos - 1]
        after = self._timestamps[pos]
        if abs(target - before) <= abs(target - after):
            return pos - 1
        return pos

    def get_frame_at_time(self, time_seconds: float, relative: bool = False) -> CameraFrame:
        """
        Retrieve the frame closest to a given timestamp or relative offset.
        """
        idx = self.find_nearest_index(time_seconds, relative=relative)
        return self.get_frame(idx)

    def iter_frames(
        self,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
        fps: float | None = None,
    ) -> Iterator[CameraFrame]:
        """
        Efficiently stream frames without loading the entire parquet file into RAM.

        Args:
            start: Start frame index (default: 0).
            stop: Stop frame index (default: end of recording).
            step: Frame index step increment (default: 1).
            fps: If specified, downsamples and yields frames at approximately this FPS rate.
        """
        if stop is None or stop > self._total_rows:
            stop = self._total_rows

        if fps is not None and 0 < fps < (self.fps - 0.1):
            # Sample boundary timestamps when downsampling below native rate
            origin = self._timestamps[start]
            next_sample = 0
            for idx in range(start, stop, step):
                elapsed = self._timestamps[idx] - origin
                if elapsed + 1e-6 < next_sample / fps:
                    continue
                next_sample = math.floor((elapsed + 1e-6) * fps) + 1
                yield self.get_frame(idx)
        else:
            # Native frame rate: yield all frames
            for idx in range(start, stop, step):
                yield self.get_frame(idx)

    def __iter__(self) -> Iterator[CameraFrame]:
        return self.iter_frames()

    def frames(
        self, fps: float | None = None, max_dim: int = 384, relative: bool = True
    ) -> Iterator[tuple[int, Image.Image]]:
        """
        Yield (timestamp_us, image) compatible with DriveSearch's `media.frames()` pipeline.

        Args:
            fps: Optional target FPS downsampling.
            max_dim: Maximum dimension for thumbnail/embedding generation (default: 384).
            relative: If True (default), yields relative microseconds from start of recording.
                      If False, yields absolute UNIX epoch microseconds.
        """
        for frame in self.iter_frames(fps=fps):
            ts = round(frame.relative_time * 1_000_000) if relative else frame.timestamp_us
            yield ts, frame.to_image(max_dim=max_dim)

    def export_video(
        self,
        output_path: str | Path,
        fps: float | None = None,
        start: int = 0,
        stop: int | None = None,
        max_dim: int | None = None,
    ) -> Path:
        """
        Export frames to an MP4 video file.

        Pipes raw JPEG bytes directly into ffmpeg stdin with zero Python decode overhead
        when imageio-ffmpeg is available, or falls back to cv2.VideoWriter.
        """
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        target_fps = fps if (fps is not None and fps > 0) else self.fps
        if target_fps <= 0:
            target_fps = 30.0

        if stop is None:
            stop = self._total_rows

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe() if imageio_ffmpeg else None

        if ffmpeg_exe is not None:
            vf_args = []
            if max_dim is not None:
                vf_args = [
                    "-vf",
                    f"scale=w='min(iw,{max_dim})':h='min(ih,{max_dim})':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
                ]
            cmd = [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(target_fps),
                "-i", "pipe:0",
                *vf_args,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                for frame in self.iter_frames(start=start, stop=stop):
                    proc.stdin.write(frame.data)
                proc.stdin.close()
                _, stderr = proc.communicate()
                if proc.returncode != 0:
                    raise RuntimeError(f"FFmpeg encoding failed: {stderr.decode('utf-8', errors='replace')}")
            except Exception:
                proc.kill()
                raise
            return out

        # Fallback using OpenCV VideoWriter
        if cv2 is None:
            raise RuntimeError("Neither imageio-ffmpeg nor OpenCV (cv2) is available for video export.")

        w, h = self.image_size
        if max_dim is not None and max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            w = max(1, round(w * scale))
            w = w if w % 2 == 0 else w - 1
            h = max(1, round(h * scale))
            h = h if h % 2 == 0 else h - 1

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out), fourcc, target_fps, (w, h))
        try:
            for frame in self.iter_frames(start=start, stop=stop):
                bgr = frame.to_numpy(rgb=False)
                if (bgr.shape[1], bgr.shape[0]) != (w, h):
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                writer.write(bgr)
        finally:
            writer.release()

        return out

    def summary(self) -> str:
        """Return a formatted string describing the camera recording."""
        start_str = self.start_time.strftime("%Y-%m-%d %H:%M:%S UTC")
        end_str = self.end_time.strftime("%Y-%m-%d %H:%M:%S UTC")
        file_mb = self.path.stat().st_size / (1024 * 1024)
        return (
            f"Camera Parquet File: {self.path.name}\n"
            f"  Frames:      {self.num_frames:,}\n"
            f"  Resolution:  {self.width}x{self.height} (RGB JPEG)\n"
            f"  FPS:         {self.fps:.2f}\n"
            f"  Duration:    {self.duration:.2f} seconds ({self.duration / 60:.2f} minutes)\n"
            f"  Time Range:  {start_str} -> {end_str}\n"
            f"  File Size:   {file_mb:.1f} MB ({self.path.stat().st_size:,} bytes)\n"
            f"  Row Groups:  {len(self._rg_counts)} (batch sizes: {self._rg_counts[:3]}...)"
        )

    def close(self) -> None:
        """Release parquet file handles and cached row groups."""
        self._cached_rg_table = None
        self._cached_rg_idx = None
        if hasattr(self._pf, "close"):
            try:
                self._pf.close()
            except Exception:
                pass

    def __enter__(self) -> CameraReader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<CameraReader '{self.path.name}' frames={self.num_frames} fps={self.fps:.1f} size={self.width}x{self.height}>"


def main(args: list[str] | None = None) -> int:
    """CLI entrypoint for inspecting and extracting camera frames."""
    parser = argparse.ArgumentParser(description="Read and inspect DriveSearch camera stream parquet files.")
    parser.add_argument(
        "parquet_path",
        nargs="?",
        default=r"data/prq/20250910_050847_split-008_cam.parquet",
        help="Path to camera parquet file (defaults to demo split-008_cam.parquet)",
    )
    parser.add_argument("--save-frame", type=int, metavar="INDEX", help="Save frame INDEX to disk")
    parser.add_argument("--output", "-o", type=str, default="frame.jpg", help="Output file path for saved frame or video")
    parser.add_argument("--export-video", action="store_true", help="Export frames to MP4 video")
    parser.add_argument("--fps", type=float, default=None, help="Target FPS for export or sampling")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames for export")

    parsed = parser.parse_args(args)
    p = Path(parsed.parquet_path)
    if not p.exists():
        print(f"Error: Parquet file not found at '{p}'", file=sys.stderr)
        return 1

    with CameraReader(p) as reader:
        print(reader.summary())
        print()

        if parsed.save_frame is not None:
            idx = parsed.save_frame
            frame = reader.get_frame(idx)
            out_file = frame.save(parsed.output)
            print(f"Saved frame {idx} ({frame.datetime.isoformat()}) to {out_file}")

        if parsed.export_video:
            out_path = Path(parsed.output if parsed.output.endswith(".mp4") else "camera_clip.mp4")
            stop = parsed.max_frames if parsed.max_frames else None
            print(f"Exporting video to {out_path} at {parsed.fps or reader.fps:.1f} FPS...")
            saved = reader.export_video(out_path, fps=parsed.fps, stop=stop)
            print(f"Video exported successfully to {saved} ({saved.stat().st_size:,} bytes)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
