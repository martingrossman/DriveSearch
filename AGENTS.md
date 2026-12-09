# DriveSearch

DriveSearch is an offline semantic video search project supporting macOS (Apple Silicon MPS), Linux (NVIDIA CUDA / CPU), and Windows (NVIDIA CUDA / CPU). It uses a Two-Stage Hybrid architecture combining Google SigLIP 2 scene embeddings with YOLO-World v2 open-vocabulary object detection. Use project-local tooling and keep video, model, and index data out of Git.

- Run `./setup.sh` (or `.\setup.ps1` on Windows) to create the virtual environment, fetch the models and demo clips, and index and benchmark the demo library. Run `./start.sh` (or `.\start.ps1` on Windows) to serve the frontend on IPv4 loopback.
- Device selection defaults to `auto` (MPS on Apple Silicon, CUDA on NVIDIA Linux/Windows, CPU fallback). Keep video frames independent of filenames, annotations, and any network service during inference.
- Preserve the row order between SQLite timestamps, detections, Float16 NumPy arrays, and thumbnails. Use the existing cross-platform write lock (fcntl on POSIX, LockFileEx on Windows) and per-video shard publication when changing index storage.
- Validate changes with `.venv/bin/python -m unittest discover -s tests -v` (or `.venv\Scripts\python.exe` on Windows) and use `python -m drivesearch verify --demo` for the real model and search path.
- Keep demo source, author, license, and original download references in `scripts/video_sources.json` and `VIDEO_SOURCES.md`.
- Use the GitHub API for repository file edits. Publish locally created commits with `git push` from the command line.
