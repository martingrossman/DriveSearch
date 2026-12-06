"""JPEG camera recordings with split seconds and nanoseconds timestamps."""

from __future__ import annotations

from collections import deque
from fractions import Fraction
from io import BytesIO
from statistics import median

import av
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

MICROSECONDS = Fraction(1, 1_000_000)
TIME_COLUMNS = ["timestamp_secondsHi", "timestamp_seconds", "timestamp_nanoseconds"]


def _records(path, *, include_images):
    """Stream recording-relative microseconds and optional Arrow binary scalars."""
    with pq.ParquetFile(path) as source:
        schema = source.schema_arrow
        missing = [name for name in [*TIME_COLUMNS, "data"] if name not in schema.names]
        if missing:
            raise ValueError(f"{path.name} is missing camera columns: {', '.join(missing)}")
        for name in TIME_COLUMNS:
            if not pa.types.is_integer(schema.field(name).type):
                raise ValueError(f"{name} must be an integer in {path.name}.")
        image_type = schema.field("data").type
        if not (pa.types.is_binary(image_type) or pa.types.is_large_binary(image_type)):
            raise ValueError(f"Expected binary JPEGs in the data column of {path.name}.")

        columns = [*TIME_COLUMNS, "data"] if include_images else TIME_COLUMNS
        origin_ns = None
        previous_us = -1
        row = 0
        for batch in source.iter_batches(batch_size=16 if include_images else 4096, columns=columns):
            timestamps = [batch.column(name).to_pylist() for name in TIME_COLUMNS]
            images = batch.column("data") if include_images else None
            for i, (high, low, nanos) in enumerate(zip(*timestamps)):
                row += 1
                if (high is None or low is None or nanos is None
                        or not 0 <= high < 2**32 or not 0 <= low < 2**32 or not 0 <= nanos < 10**9):
                    raise ValueError(f"Invalid camera timestamp at row {row} in {path.name}.")
                absolute_ns = ((high << 32) + low) * 1_000_000_000 + nanos
                if origin_ns is None:
                    origin_ns = absolute_ns
                stamp = (absolute_ns - origin_ns + 500) // 1000
                if stamp <= previous_us:
                    raise ValueError(f"Camera timestamps must increase at microsecond precision (row {row}).")
                previous_us = stamp
                yield stamp, images[i] if include_images else None


def duration(path):
    previous = None
    recent_intervals = deque(maxlen=31)
    for stamp, _ in _records(path, include_images=False):
        if previous is not None:
            recent_intervals.append(stamp - previous)
        previous = stamp
    if previous is None:
        raise ValueError(f"Camera recording {path.name} has no frames.")
    # The last image has no successor to specify its display duration.
    last_interval = round(median(recent_intervals)) if recent_intervals else 1_000_000
    return (previous + last_interval) / 1_000_000


def _decode(payload, stamp, draft_size=None):
    if not payload.is_valid or not len(payload.as_buffer()):
        raise ValueError(f"Missing camera JPEG at {stamp / 1e6:.6f} seconds.")
    try:
        with Image.open(BytesIO(payload.as_buffer()), formats=("JPEG",)) as image:
            if draft_size:
                image.draft("RGB", draft_size)
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid camera JPEG at {stamp / 1e6:.6f} seconds.") from exc


def sampled_jpegs(path, fps):
    # Compare integer timestamps with rational sampling boundaries. Never
    # fabricate a sample inside a gap or decode JPEGs between boundaries.
    rate = Fraction(str(fps))
    scale = 1_000_000 * rate.denominator
    next_sample = 0
    for stamp, payload in _records(path, include_images=True):
        tick = stamp * rate.numerator
        if tick >= next_sample * scale:
            yield stamp, payload
            next_sample = tick // scale + 1


def frames(path, fps):
    for stamp, payload in sampled_jpegs(path, fps):
        yield stamp, _decode(payload, stamp)


def make_proxy(path, duration_s, destination):
    end_us = round(duration_s * 1_000_000)
    with pq.ParquetFile(path) as source:
        rate = Fraction(source.metadata.num_rows * 1_000_000, end_us).limit_denominator(1001)

    with av.open(str(destination), "w", format="mp4", options={"movflags": "+faststart"}) as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.pix_fmt = "yuv420p"
        stream.time_base = MICROSECONDS
        stream.codec_context.time_base = MICROSECONDS
        stream.codec_context.max_b_frames = 0
        stream.codec_context.thread_count = 4
        stream.options = {"preset": "veryfast", "crf": "23"}
        size = None
        last_stamp = None
        for stamp, payload in _records(path, include_images=True):
            image = _decode(payload, stamp, draft_size=size)
            if size is None:
                scale = min(1.0, 1920 / image.width, 1080 / image.height)
                size = tuple(max(2, 2 * round(side * scale / 2)) for side in image.size)
                stream.width, stream.height = size
            frame = av.VideoFrame.from_image(image).reformat(*size, format="yuv420p")
            frame.pts = stamp
            frame.time_base = MICROSECONDS
            for packet in stream.encode(frame):
                output.mux(packet)
            last_stamp = stamp

        for packet in stream.encode():
            if packet.pts == last_stamp:
                packet.duration = end_us - last_stamp
            output.mux(packet)
