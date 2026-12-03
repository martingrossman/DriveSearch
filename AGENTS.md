# DriveSearch

DriveSearch is an offline semantic video search project for Apple Silicon macOS. Use project-local tooling and keep video, model, and index data out of Git.

- Run `./setup.sh` to create the virtual environment, fetch the model and demo clips, and index and benchmark the demo library. Run `./start.sh` to serve the frontend on IPv4 loopback.
- Keep PyTorch MPS as the default on Apple Silicon. Keep video frames independent of filenames, annotations, and any network service during inference.
- Preserve the row order between SQLite timestamps, Float16 NumPy arrays, and thumbnails. Use the existing write lock and per-video shard publication when changing index storage.
- Validate changes with `.venv/bin/python -m unittest discover -s tests -v` and use `.venv/bin/python -m drivesearch verify --demo` for the real model and search path.
- Keep demo source, author, license, and original download references in `scripts/video_sources.json` and `VIDEO_SOURCES.md`.
