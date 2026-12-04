✦ Complete Pipeline Status (Two-Stage Hybrid: YOLO-World v2 + SigLIP 2)

  1. Library Indexing & Object Detection
   - Indexed: 20/20 demo videos (3,520 frames at 1 FPS).
   - Holistic Vectors: Google SigLIP 2 Base (768-dim, Float16).
   - Discrete Detections: YOLO-World v2 (yolov8s-worldv2.pt) indexed across 12 domain classes into SQLite `detections` table (car: 6,237, pedestrian: 912, truck: 827, bus: 780, etc.).
   - Proxies: H.264 MP4 copies reused across reindexing runs with zero ffmpeg transcode overhead.
   - Hardware: NVIDIA RTX A1000 Laptop GPU (device=cuda).
   - Errors: 0.

  2. Verification (python -m drivesearch verify --demo)
   - All 5 benchmark queries verified against the live two-stage hybrid model:
     - "Foggy road with cars" &rarr; demo/01-foggy-ljubljana-at-night.webm (frame 919)
     - "Cars in heavy snowfall" &rarr; demo/08-cars-stuck-in-shimla-snow.webm (frame 4)
     - "A pedestrian crossing the street" &rarr; demo/06-cycling-past-snowbanks.webm (frame 36)
     - "Wet pavement and rain while driving" &rarr; demo/02-rainy-drive-in-matanzas.webm (frame 7)
     - "A truck on a highway" &rarr; demo/13-maryland-i495-eastbound.webm (frame 122)
   - Validated ranking order, JPEG thumbnails, and HTTP 206 MP4 byte-range video streaming.
   - Verified that compound queries (e.g., "pedestrian in rain") return 0 false positives when the subject is absent, while strictly ranking frames containing verified subjects when present.

  3. Benchmark (python -m drivesearch benchmark)
   - First query (with model load): ~3,900 ms
   - Warm query total latency: Median 32.8 ms to 72.9 ms
     - Text encoder on CUDA: ~26 ms
     - Exact cosine scan & merge (3,520 frames): ~47 ms
   - Saved report to data/benchmark.json.

  4. Live Web Server
   - Running locally in background at: http://127.0.0.1:8765/
   - Status endpoint (/api/status), search queries (sunny, snow, rain, pedestrian), JPEG thumbnails, and video playback endpoints confirmed functional.
