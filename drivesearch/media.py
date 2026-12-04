from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import av
import imageio_ffmpeg
from PIL import Image

EXTENSIONS = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".ogv", ".ogg",
              ".mts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".ts", ".parquet"}


@dataclass(frozen=True)
class Media:
    duration: float
    video_stream: int
    direct: bool


def probe(path: Path) -> Media:
    if path.suffix.lower() == ".parquet":
        from .camera_reader import CameraReader
        with CameraReader(path) as reader:
            return Media(max(0.0, reader.duration), 0, False)

    with av.open(str(path)) as container:
        videos = [s for s in container.streams.video if not (s.disposition & type(s.disposition).attached_pic)]
        if not videos:
            raise ValueError("No video track found.")
        video = videos[0]
        if video.duration is not None and video.time_base:
            origin = (container.start_time or 0) / av.time_base
            start = float((video.start_time or 0) * video.time_base)
            duration = float(video.duration * video.time_base) + max(0, start - origin)
        else:
            duration = (container.duration or 0) / av.time_base
        audio = container.streams.audio
        direct = (
            path.suffix.lower() in {".mp4", ".m4v"}
            and video.codec_context.name == "h264"
            and video.codec_context.pix_fmt in {"yuv420p", "yuvj420p"}
            and all(s.codec_context.name in {"aac", "mp3"} for s in audio)
            and len(container.streams.video) == 1
        )
        return Media(max(0.0, duration), video.index, direct)


def frames(path: Path, media: Media, fps: float):
    """Yield the first decoded frame at or after each sampling boundary."""
    if path.suffix.lower() == ".parquet":
        from .camera_reader import CameraReader
        with CameraReader(path) as reader:
            yield from reader.frames(fps=fps, max_dim=1280, relative=True)
        return

    with av.open(str(path)) as container:
        stream = container.streams[media.video_stream]
        stream.codec_context.thread_count = 4
        stream.thread_type = "AUTO"
        origin = (container.start_time / av.time_base if container.start_time is not None
                  else float((stream.start_time or 0) * stream.time_base))
        next_sample = 0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            timestamp = frame.time - origin
            if timestamp + 1e-6 < next_sample / fps:
                continue
            timestamp = max(0.0, timestamp)
            next_sample = math.floor((timestamp + 1e-6) * fps) + 1
            sar = stream.sample_aspect_ratio or 1
            display_width = frame.width * float(sar)
            scale = min(1.0, 384 / max(display_width, frame.height))
            converted = frame.reformat(
                width=max(1, round(display_width * scale)),
                height=max(1, round(frame.height * scale)), format="rgb24",
            )
            image = converted.to_image()
            rotation = getattr(frame, "rotation", 0)
            if rotation:
                image = image.rotate(rotation, expand=True, resample=Image.Resampling.BICUBIC)
            yield round(timestamp * 1_000_000), image


def make_proxy(source: Path, media: Media, destination: Path):
    if source.suffix.lower() == ".parquet":
        from .camera_reader import CameraReader
        with CameraReader(source) as reader:
            reader.export_video(destination, max_dim=1920)
        return

    # Keep a browser-compatible copy beside its embeddings; leave the input untouched.
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(source), "-map", f"0:{media.video_stream}", "-map", "0:a:0?",
        "-vf", "scale=w='min(iw,1920)':h='min(ih,1080)':force_original_aspect_ratio=decrease:"
        "force_divisible_by=2,setsar=1",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-threads", "4", "-c:a", "aac", "-ac", "2", "-movflags", "+faststart", str(destination),
    ]
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Could not create browser playback copy. {completed.stderr.strip()[-500:]}")
