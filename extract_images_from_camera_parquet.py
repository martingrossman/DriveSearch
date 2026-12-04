"""Extract and inspect camera images from a Parquet stream file."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from drivesearch.camera_reader import CameraReader


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract images and inspect camera parquet files.")
    parser.add_argument(
        "parquet_path",
        nargs="?",
        default="data/prq/20250910_050847_split-008_cam2.parquet",
        help="Path to camera parquet file (default: data/prq/20250910_050847_split-008_cam2python.parquet)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("extracted_frames"),
        help="Directory to save extracted frames (default: extracted_frames)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Sampling rate in FPS for extracting frames (default: 1.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=10,
        help="Maximum number of frames to extract (default: 10, use 0 for all)",
    )
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Only run the demonstration and save frame_0000.jpg without batch extraction",
    )

    parsed = parser.parse_args(args)
    parquet_file = Path(parsed.parquet_path)

    if not parquet_file.exists():
        print(f"Error: Parquet file not found at '{parquet_file}'", file=sys.stderr)
        return 1

    # 1. Open the camera parquet file
    with CameraReader(parquet_file) as reader:
        print(reader.summary())
        print("-" * 60)

        # Random access by index (supports negative indexing and slicing)
        frame0 = reader[0]
        last_frame = reader[-1]

        # Inspect timestamps and metadata
        print(f"First frame timestamp: {frame0.datetime} (epoch: {frame0.timestamp}s)")
        print(f"Last frame timestamp:  {last_frame.datetime} (relative: {last_frame.relative_time:.2f}s)")

        # Decode to PIL Image or NumPy array
        pil_img = frame0.to_image()               # PIL.Image (RGB, 2696x1360)
        thumb = frame0.to_image(max_dim=384)      # Resized thumbnail
        arr = frame0.to_numpy(rgb=True)           # uint8 NumPy array (1360, 2696, 3)
        print(f"Decoded image: {pil_img.size} {pil_img.mode}, thumbnail: {thumb.size}, array shape: {arr.shape}")

        # Save sample frame to disk (instant & lossless: writes raw JPEG bytes directly)
        sample_path = Path("frame_0000.jpg")
        frame0.save(sample_path)
        print(f"Saved sample frame to '{sample_path}' ({sample_path.stat().st_size:,} bytes)")

        # Binary search seek by timestamp (seconds from start or absolute epoch)
        frame_at_10s = reader.get_frame_at_time(10.0, relative=True)
        print(f"Frame at 10.0s: index #{frame_at_10s.index} (actual: {frame_at_10s.relative_time:.3f}s)")

        if not parsed.demo_only:
            # Memory-efficient iteration with optional FPS downsampling
            out_dir = parsed.output_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            print("-" * 60)
            print(f"Extracting frames at {parsed.fps} FPS into '{out_dir}'...")

            count = 0
            limit = parsed.max_frames if parsed.max_frames > 0 else float("inf")
            for frame in reader.iter_frames(fps=parsed.fps):
                if count >= limit:
                    break
                out_path = out_dir / f"frame_{frame.index:04d}_{frame.relative_time:06.2f}s.jpg"
                frame.save(out_path)
                print(f"  [{count + 1}/{parsed.max_frames if parsed.max_frames > 0 else 'all'}] "
                      f"Frame #{frame.index:04d} @ {frame.relative_time:5.2f}s -> {out_path.name}")
                count += 1

            print(f"Done! Successfully extracted {count} frames into '{out_dir}'.")

        # Drop-in compatibility with DriveSearch indexer pipeline: yields (timestamp_us, image)
        pipeline_count = sum(1 for _ in reader.frames(fps=parsed.fps, max_dim=384))
        print(f"DriveSearch pipeline test: {pipeline_count} frames sampled at {parsed.fps} FPS.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
