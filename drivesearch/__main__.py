from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from .config import DATA, DEFAULT_FPS, MODEL, MODEL_DIR, MODEL_FILES, REVISION, SOURCES, VIDEOS, select_source, selected_source

MODEL_SHA256 = "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"
BENCH_QUERIES = (
    "Foggy road with cars",
    "Cars in heavy snowfall",
    "A pedestrian crossing the street",
    "Wet pavement and rain while driving",
    "A truck on a highway",
)


def download_model():
    import huggingface_hub

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not all((MODEL_DIR / name).is_file() for name in MODEL_FILES):
        huggingface_hub.snapshot_download(
            repo_id=MODEL, revision=REVISION, allow_patterns=MODEL_FILES, local_dir=MODEL_DIR,
        )
    with (MODEL_DIR / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
            raise RuntimeError("The downloaded SigLIP 2 weights did not match the published SHA-256.")
    print(f"SigLIP 2 ready in {MODEL_DIR}", flush=True)

    yolo_file = MODEL_DIR / "yolov8s-worldv2.pt"
    if not yolo_file.is_file():
        print("Downloading YOLO-World open-vocabulary detector...", flush=True)
        from ultralytics import YOLO
        YOLO("yolov8s-worldv2.pt")
        cwd_yolo = Path("yolov8s-worldv2.pt")
        if cwd_yolo.is_file():
            cwd_yolo.replace(yolo_file)
    print(f"YOLO-World ready in {MODEL_DIR}", flush=True)


def retry_delay(response, attempt):
    hint = response.headers.get("Retry-After") if response is not None else None
    if hint:
        if hint.isdigit():
            return max(1, int(hint))
        try:
            expires = parsedate_to_datetime(hint)
            return max(1, (expires - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError):
            pass
    return min(240, 40 * 2 ** attempt)


def download_videos():
    import httpx

    from .media import probe

    manifest = json.loads(SOURCES.read_text(encoding="utf-8"))
    folder = VIDEOS / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(90, connect=25)
    user_agent = "DriveSearch/1.0 (https://github.com/drivesearch/drivesearch; drivesearch@example.org) python-httpx/0.28.1"

    with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": user_agent}) as client:
        for index, item in enumerate(manifest, 1):
            destination = folder / item["filename"]
            if destination.exists():
                media = probe(destination)
                if media.duration <= 0 or abs(media.duration - item["seconds"]) > max(2, 0.02 * item["seconds"]):
                    raise RuntimeError(f"Unexpected duration for {destination.name}. Remove the incomplete file and retry.")
                print(f"Already present: {destination.name}", flush=True)
                continue

            print(f"Downloading {index}/{len(manifest)}: {destination.name}", flush=True)
            with tempfile.TemporaryDirectory(prefix=".download-", dir=folder) as temp:
                path = Path(temp) / destination.name
                for attempt in range(5):
                    try:
                        with client.stream("GET", item["download"]) as response:
                            response.raise_for_status()
                            with path.open("wb") as file:
                                for chunk in response.iter_bytes(chunk_size=256 * 1024):
                                    file.write(chunk)
                        break
                    except (httpx.HTTPStatusError, httpx.TransportError) as error:
                        response = error.response if isinstance(error, httpx.HTTPStatusError) else None
                        temporary = response is None or response.status_code in {429, 500, 502, 503, 504}
                        if not temporary or attempt == 4:
                            raise RuntimeError(f"Could not download {destination.name}. {error}") from error
                        delay = retry_delay(response, attempt)
                        status = str(response.status_code) if response is not None else "connection interrupted"
                        print(f"Wikimedia returned {status}. Retrying this clip in {delay:.0f} seconds.", flush=True)
                        time.sleep(delay)

                media = probe(path)
                if media.duration <= 0 or abs(media.duration - item["seconds"]) > max(2, 0.02 * item["seconds"]):
                    raise RuntimeError(f"Unexpected duration for {destination.name}: {media.duration:.2f} seconds.")
                path.replace(destination)
                print(f"Downloaded {destination.name} ({media.duration:.1f} s)", flush=True)
            # Leave room for other clients on shared connections and avoid bursts.
            if index < len(manifest):
                time.sleep(7)

    print(f"{len(manifest)} licensed demo videos available in {folder}", flush=True)


def progress_reporter():
    last_line = None

    def show(progress):
        nonlocal last_line
        line = (f"{progress['done']}/{progress['total']} videos · {progress['stage']}"
                + (f": {progress['file']}" if progress["file"] else ""))
        if line != last_line:
            print(line, flush=True)
            last_line = line
    return show


def verify_app(store, encoder, demo=False):
    from fastapi.testclient import TestClient

    from .web import create_app

    original = store.stats()
    if original["frames"] == 0:
        raise RuntimeError("Index the video library before verification.")
    if store.single_file:
        expected = store.single_file.relative_to(store.videos).as_posix()
        if set(store.rows()) != {expected}:
            raise RuntimeError("The index does not contain exactly the selected source.")
    if demo:
        expected = {"demo/" + item["filename"] for item in json.loads(SOURCES.read_text(encoding="utf-8"))}
        missing = expected - store.rows().keys()
        if missing:
            raise RuntimeError("Demo clips missing from the index: " + ", ".join(sorted(missing)))

    checks = []
    with TestClient(create_app(store, encoder), base_url="http://127.0.0.1") as client:
        for path, content in [("/", "DriveSearch"), ("/static/app.js", "loadMatch")]:
            response = client.get(path)
            response.raise_for_status()
            if content not in response.text:
                raise RuntimeError(f"Unexpected application content at {path}.")
        client.get("/api/status").raise_for_status()
        queries = BENCH_QUERIES if demo else ("the view ahead from the camera",)
        for query in queries:
            response = client.get("/api/search", params={"q": query})
            response.raise_for_status()
            results = response.json()["results"]
            if not results or any(a["score"] < b["score"] for a, b in zip(results, results[1:])):
                raise RuntimeError(f"Expected ranked results for {query!r}.")
            hit = results[0]
            if not 0 <= hit["start"] <= hit["time"] <= hit["end"]:
                raise RuntimeError(f"Invalid timestamps for {hit['filename']}.")
            thumbnail = client.get(hit["thumbnail"])
            thumbnail.raise_for_status()
            if not thumbnail.content.startswith(b"\xff\xd8"):
                raise RuntimeError("The thumbnail is not JPEG.")
            video = client.get(hit["video"], headers={"Range": "bytes=0-255"})
            if video.status_code != 206 or len(video.content) != 256 or b"ftyp" not in video.content[:16]:
                raise RuntimeError("Video playback endpoint did not return valid MP4 byte ranges.")
            checks.append({"query": query, "top_file": hit["filename"], "time": hit["time"],
                           "cosine": hit["score"]})
    print(json.dumps({"device": encoder.device, "checks": checks}, indent=2))


def benchmark(store, encoder, indexing, iterations, destination):
    from .search import search

    stats = store.stats()
    if not stats["frames"]:
        raise RuntimeError("Index the video library before benchmarking.")

    started = time.perf_counter()
    encoder.warmup()
    first = search(store, encoder, BENCH_QUERIES[0])
    warmup_ms = (time.perf_counter() - started) * 1000
    runs = [search(store, encoder, BENCH_QUERIES[i % len(BENCH_QUERIES)]) for i in range(iterations)]

    def measure(key):
        values = sorted(run[key] for run in runs)
        return {"median": round(statistics.median(values), 2),
                "p95": round(statistics.quantiles(values, n=20, method="inclusive")[-1], 2)}

    report = {
        "device": encoder.device, "model": MODEL, "revision": REVISION,
        "stats": stats, "model_bytes": sum((MODEL_DIR / item).stat().st_size for item in MODEL_FILES),
        "indexing": indexing,
        "indexing_frames_per_second": (
            round(indexing["frames"] / indexing["seconds"], 2)
            if indexing.get("seconds") and indexing.get("frames") else None
        ),
        "first_query_with_model_load_ms": round(warmup_ms, 2),
        "first_query_top_hit": first["results"][0] if first["results"] else None,
        "search_iterations": iterations, "warm_query_ms": measure("elapsed_ms"),
        "warm_text_encoder_ms": measure("encode_ms"), "warm_exact_scan_and_merge_ms": measure("search_ms"),
    }
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False, encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
        temporary = file.name
    os.replace(temporary, destination)
    print(json.dumps(report, indent=2))
    print(f"Benchmark saved to {destination}")


def main():
    parser = argparse.ArgumentParser(prog="python -m drivesearch")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("download-model")
    commands.add_parser("download-videos")
    commands.add_parser("stats")
    source = commands.add_parser("source", help="Show or select the persistent index input.")
    choice = source.add_mutually_exclusive_group()
    choice.add_argument("file", nargs="?", type=Path, help="Index only this media file inside the data directory.")
    choice.add_argument("--videos", action="store_true", help="Switch back to the data/videos library.")
    choice.add_argument("--prq", action="store_true", help="Review all camera Parquets under data/prq in a separate index.")
    index = commands.add_parser("index")
    index.add_argument("--fps", type=float)
    index.add_argument("--batch-size", type=int, default=24)
    index.add_argument("--force", action="store_true")
    index.add_argument("--detector-mode", choices=["single", "fog"], help="Reuse the last mode if omitted.")
    verify = commands.add_parser("verify")
    verify.add_argument("--demo", action="store_true")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--iterations", type=int, default=25)
    bench.add_argument("--reindex", action="store_true")
    bench.add_argument("--fps", type=float, default=DEFAULT_FPS)
    bench.add_argument("--detector-mode", choices=["single", "fog"], help="Detector to use with --reindex.")
    comparison = commands.add_parser("compare-detector", help="Compare experimental crop classifications with saved Parquet box reviews.")
    comparison.add_argument("--development-recording", action="append", default=[], metavar="PATH",
                            help="Report this recording separately from other recordings. Repeat for adjacent clips from the same drive.")
    comparison.add_argument("--include-pending", action="store_true", help="Also preview suggestions for unreviewed boxes.")
    scenes = commands.add_parser("compare-scenes", help="Compare open-text scene rankings on a sample of local footage.")
    scenes.add_argument("--download", action="store_true", help="Fetch the pinned NaFlex and BLIP weights before comparing.")
    scenes.add_argument("--query", action="append", help="Compare this phrase. Repeat for multiple phrases.")
    scenes.add_argument("--samples-per-recording", type=int, default=4)
    scenes.add_argument("--development-recording", action="append", default=[], metavar="PATH")
    scenes.add_argument("--judgments", type=Path, help="Optional JSON relevance judgments keyed by recording, microseconds and query.")
    for command in (index, verify, bench, comparison, scenes):
        command.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"],
                             default=os.environ.get("DRIVESEARCH_DEVICE", "auto"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.action == "download-model":
        download_model()
        return 0
    if args.action == "download-videos":
        download_videos()
        return 0
    if args.action == "source":
        if args.file is not None:
            from .media import EXTENSIONS

            if args.file.suffix.lower() not in EXTENSIONS:
                parser.error(f"Unsupported source file extension: {args.file.suffix}")
            select_source(args.file)
        elif args.prq:
            if not (DATA / "prq").is_dir():
                parser.error("The data/prq folder does not exist.")
            select_source(DATA / "prq")
        elif args.videos:
            select_source(None)
        print(selected_source() or VIDEOS)
        return 0

    if args.action == "compare-detector":
        from .detector_comparison import compare
        compare(args.device, set(args.development_recording), args.include_pending)
        return 0

    if args.action == "compare-scenes":
        from .scene_comparison import QUERIES, compare
        if not 1 <= args.samples_per_recording <= 100:
            parser.error("--samples-per-recording must be between 1 and 100")
        judgments = json.loads(args.judgments.read_text(encoding="utf-8")) if args.judgments else None
        compare(args.device, args.query or QUERIES, args.samples_per_recording, set(args.development_recording),
                args.download, judgments)
        return 0

    from .store import Store

    store = Store()
    if args.action == "stats":
        print(json.dumps(store.stats(), indent=2))
        return 0

    from .encoder import Encoder
    from .indexer import index_library

    encoder = Encoder(args.device)
    if args.action == "index":
        if not 1 <= args.batch_size <= 96:
            parser.error("--batch-size must be between 1 and 96.")
        fps = args.fps if args.fps is not None else (2.0 if store.review else DEFAULT_FPS)
        outcome = index_library(store, encoder, fps, args.batch_size, args.force, progress_reporter(),
                                detector_mode=args.detector_mode)
        print(json.dumps(outcome, indent=2))
        return 0 if outcome["state"] == "finished" else 1
    if args.action == "verify":
        verify_app(store, encoder, args.demo)
        return 0

    if args.iterations < 2:
        parser.error("--iterations must be at least 2.")
    destination = (store.root if store.single_file or store.review else DATA) / "benchmark.json"
    if args.reindex:
        with tempfile.TemporaryDirectory(prefix="benchmark-index-", dir=DATA) as temporary:
            scratch = Store(temporary, store.videos, single_file=store.single_file, review=store.review)
            mode = args.detector_mode or store.read_progress().get("detector_mode", "single")
            result = index_library(scratch, encoder, args.fps, batch_size=24,
                                   announce=progress_reporter(), detector_mode=mode)
            if result["state"] != "finished":
                raise RuntimeError(f"Benchmark indexing failed: {result['errors']}")
            benchmark(scratch, Encoder(args.device), result, args.iterations, destination)
    else:
        last_index = store.root / "last-successful-index.json"
        report = store.read_progress()
        if (report["state"] != "finished" or not report.get("indexed")) and last_index.is_file():
            report = json.loads(last_index.read_text(encoding="utf-8"))
        benchmark(store, encoder, report, args.iterations, destination)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BlockingIOError:
        print("DriveSearch: Another indexer is updating this database. "
              "The website shows its progress under Manage index.", file=sys.stderr)
        sys.exit(1)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"DriveSearch: {error}", file=sys.stderr)
        sys.exit(1)
