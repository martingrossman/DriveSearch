
✦ Complete Pipeline Status

  1. Library Indexing
   - Indexed: 20/20 demo videos (3,520 frames at 1 FPS).
   - Proxies: All WebM clips transcoded to browser-compatible H.264 MP4 copies.
   - Hardware: NVIDIA RTX A1000 Laptop GPU (device=cuda).
   - Errors: 0.

  2. Verification (python -m drivesearch verify --demo)
   - All 5 benchmark queries verified against the live model:
     - "Foggy road with cars" &rarr; demo/17-slovenian-motorway.webm
     - "Cars in heavy snowfall" &rarr; demo/08-cars-stuck-in-shimla-snow.webm
     - "A pedestrian crossing the street" &rarr; demo/06-cycling-past-snowbanks.webm
     - "Wet pavement and rain while driving" &rarr; demo/02-rainy-drive-in-matanzas.webm
     - "A truck on a highway" &rarr; demo/13-maryland-i495-eastbound.webm
   - Validated ranking order, JPEG thumbnails, and HTTP 206 MP4 byte-range video streaming.

  3. Benchmark (python -m drivesearch benchmark)
   - First query (with model load): 3,985 ms
   - Warm query total latency: Median 72.9 ms (P95: 96.0 ms)
     - Text encoder on CUDA: 26.2 ms
     - Exact cosine scan & merge (3,520 frames): 47.8 ms
   - Saved report to data/benchmark.json.

  4. Live Web Server
   - Running locally in background at: http://127.0.0.1:8765/
   - Status endpoint (/api/status), search queries (sunny, snow, rain), JPEG thumbnails, and video playback endpoints confirmed functional.
