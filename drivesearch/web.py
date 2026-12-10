from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response

from .config import DEFAULT_FPS, MAX_FPS, MIN_FPS, MODEL, ROOT, STATIC
from .encoder import Encoder
from .indexer import index_library
from .search import search
from .store import Store

log = logging.getLogger(__name__)


class IndexRequest(BaseModel):
    fps: float | None = Field(default=None, ge=MIN_FPS, le=MAX_FPS)
    force: bool = False
    detector_mode: Literal["single", "fog"] | None = None


class BoxDecision(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    box: tuple[float, float, float, float]
    revision: int = Field(ge=0)
    status: Literal["pending","correct","relabeled","false_positive"]
    corrected_label: str | None = Field(default=None, max_length=80)


class MediaResponse(Response):
    def __init__(self, store, video_id, shard, frame=None):
        super().__init__()
        self.store = store
        self.video_id = video_id
        self.shard = shard
        self.frame = frame

    async def __call__(self, scope, receive, send):
        lock = self.store.lock("assets", shared=True)
        await anyio.to_thread.run_sync(lock.__enter__)
        try:
            row = await anyio.to_thread.run_sync(self.store.video, self.video_id, self.shard)
            response = Response(status_code=404)
            if row:
                folder = self.store.shards / self.shard
                source_path = self.store.source(row)
                if self.frame is not None:
                    if source_path and source_path.suffix.lower() == ".parquet":
                        with self.store.connect() as db:
                            stamp = db.execute("SELECT timestamp_us FROM frames WHERE video_id=? AND ordinal=?", (self.video_id, self.frame)).fetchone()
                        if stamp:
                            from .camera_parquet import _records
                            payload = None
                            for s, p in _records(source_path, include_images=True):
                                if s == stamp[0]:
                                    payload = p
                                    break
                                if s > stamp[0]:
                                    break
                            if payload is not None:
                                response = Response(content=payload.as_buffer().to_pybytes(), media_type="image/jpeg")
                    else:
                        path = folder / f"{self.frame}.jpg"
                        if path.is_file():
                            response = FileResponse(path, media_type="image/jpeg")
                else:
                    path = folder / "playback.mp4" if row["proxy_bytes"] else source_path
                    if path and path.is_file():
                        response = FileResponse(path, media_type="video/mp4")
            await response(scope, receive, send)
        finally:
            lock.__exit__(None, None, None)


def create_app(store=None, encoder=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = store if store is not None else Store()
        app.state.encoder = encoder if encoder is not None else Encoder(os.environ.get("DRIVESEARCH_DEVICE", "auto"))
        app.state.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drivesearch-index")
        app.state.job = None
        app.state.job_lock = Lock()
        try:
            yield
        finally:
            app.state.executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="DriveSearch", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    @app.middleware("http")
    async def reject_cross_site_writes(request: Request, call_next):
        # A JSON content type forces a CORS preflight, which this server never approves, and a
        # foreign Origin is refused outright. Together they stop other sites from posting here.
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-site requests are not allowed."}, status_code=403)
            content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type != "application/json":
                return JSONResponse({"detail": "Send this request as application/json."}, status_code=415)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    def review_store(request):
        return request.app.state.store

    @app.get("/review")
    def review_page(request: Request):
        review_store(request)
        return FileResponse(STATIC / "review.html", headers={"Cache-Control": "no-cache"})

    @app.get("/review/scene-comparison")
    def scene_comparison(request: Request):
        report = review_store(request).scene_comparison_report
        if not report.is_file():
            raise HTTPException(404, "Run compare-scenes to generate the scene comparison.")
        return FileResponse(report, media_type="text/html", headers={"Cache-Control": "no-store",
            "Content-Security-Policy": "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'"})

    @app.get("/review/comparison")
    def detector_comparison(request: Request):
        report = review_store(request).comparison_report
        if not report.is_file():
            raise HTTPException(404, "Run the compare-detector command to generate a report.")
        return FileResponse(report, media_type="text/html", headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'",
        })

    @app.get("/api/review/options")
    def review_options(request: Request):
        from .review import options
        return options(review_store(request))

    @app.get("/api/review/report")
    def review_report(request: Request):
        from .annotations import report
        return report(review_store(request))

    @app.get("/api/review/annotations.sqlite3")
    def review_backup(request: Request):
        from .annotations import backup

        store = review_store(request)
        with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as file:
            snapshot = Path(file.name)
        try:
            backup(store.annotations, snapshot)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
            return FileResponse(snapshot, filename=f"drivesearch-annotations-{stamp}.sqlite3",
                                media_type="application/vnd.sqlite3", headers={"Cache-Control": "no-store"},
                                background=BackgroundTask(snapshot.unlink, missing_ok=True))
        except BaseException:
            snapshot.unlink(missing_ok=True)
            raise

    @app.get("/api/review/frames")
    def review_frames(request: Request, model: Literal["all","yolo","siglip","lamps","tracks","candidates"]="all",
                      label: str = Query("", max_length=80), video_id: int | None = None,
                      confidence: float = Query(0, ge=0, le=1), offset: int = Query(0, ge=0),
                      limit: int = Query(24, ge=1, le=100),
                      status: Literal["any","pending","correct","relabeled","false_positive"]="any",
                      track_source: Literal["all","observed","estimated"]="all",
                      support: Literal["supported","unsupported","all"]="supported",
                      track_id: int | None = Query(default=None, ge=1), track_run: str | None = None):
        from .review import gallery
        return gallery(review_store(request), model, label, video_id, confidence, offset, limit, status,
                       track_source=track_source, track_id=track_id, track_run=track_run, support=support)

    @app.put("/api/review/frames/{video_id}/{shard}/{ordinal}/decision")
    def review_decision(request: Request, video_id: int, shard: str, ordinal: int, change: BoxDecision):
        from .review import save_decision
        try:
            return save_decision(review_store(request), video_id, shard, ordinal, change)
        except (sqlite3.Error, OSError) as exc:
            log.exception("Could not save an annotation")
            raise HTTPException(503, "Save failed. Your box is still selected. Check disk space and try again.") from exc

    @app.get("/media/{video_id}/{shard}/picture/{ordinal}")
    def review_picture(request: Request, video_id: int, shard: str, ordinal: int):
        return MediaResponse(request.app.state.store, video_id, shard, ordinal)

    @app.get("/api/status")
    def status(request: Request):
        state = request.app.state
        store = state.store
        source = store.single_file or store.videos
        if source.is_relative_to(ROOT):
            source = source.relative_to(ROOT)
        source_name = source.as_posix()
        return {
            "stats": store.stats(), "progress": store.read_progress(),
            "index_source": source_name if store.single_file else source_name.rstrip("/") + "/",
            "source_file": store.single_file.relative_to(store.videos).as_posix() if store.single_file else None,
            "device": state.encoder.device, "model": MODEL, "default_fps": DEFAULT_FPS,
            "review_collection": True,
            "supports_fog_detector": True,
            "supports_headlights": True,
            "supports_taillights": True,
        }

    @app.get("/api/search")
    def query(request: Request, q: str = Query(min_length=1, max_length=400),
              limit: int = Query(default=24, ge=1, le=60), minimum: float | None = Query(default=None, ge=-1, le=1),
              include_likely: bool = False, mode: Literal["auto", "filtered", "direct"] = "filtered",
              weather_minimum: float | None = Query(default=None, ge=-1, le=1),
              weather_margin: float | None = Query(default=None, ge=-2, le=2)):
        if not q.strip():
            raise HTTPException(422, "Enter a search phrase.")
        state = request.app.state
        try:
            return search(state.store, state.encoder, q.strip(), limit, minimum, include_likely=include_likely,
                          mode=mode, weather_minimum=weather_minimum, weather_margin=weather_margin)
        except Exception as exc:
            log.exception("Search failed")
            raise HTTPException(503, f"Search is temporarily unavailable. {exc}") from exc

    @app.post("/api/index", status_code=202)
    def queue_index(request: Request, options: IndexRequest):
        state = request.app.state
        with state.job_lock:
            if (state.job and not state.job.done()) or state.store.read_progress()["state"] == "running":
                raise HTTPException(409, "Indexing is already running.")
            def run():
                try:
                    fps = options.fps if options.fps is not None else DEFAULT_FPS
                    index_library(state.store, state.encoder, fps, batch_size=24,
                                  force=options.force, detector_mode=options.detector_mode)
                except BlockingIOError:
                    log.info("The CLI indexer is already running.")
                except Exception:
                    log.exception("Indexing failed")

            state.job = state.executor.submit(run)
        return {"accepted": True}

    @app.get("/api/boxes/{video_id}/{ordinal}")
    def boxes(request: Request, video_id: int, ordinal: int):
        return {
            "video_id": video_id, "ordinal": ordinal,
            "boxes": request.app.state.store.frame_boxes(video_id, ordinal),
        }

    @app.api_route("/media/{video_id}/{shard}/video", methods=["GET", "HEAD"])
    def video(request: Request, video_id: int, shard: str):
        return MediaResponse(request.app.state.store, video_id, shard)

    @app.get("/media/{video_id}/{shard}/boxes")
    def playback_boxes(request: Request, video_id: int, shard: str, window: int = Query(ge=0, le=2**31-1)):
        start = window * 10_000_000
        return request.app.state.store.playback_boxes(video_id, shard, start, start + 10_000_000)

    @app.get("/media/{video_id}/{shard}/frame/{ordinal}")
    def thumbnail(request: Request, video_id: int, shard: str, ordinal: int):
        return MediaResponse(request.app.state.store, video_id, shard, frame=ordinal)

    @app.get("/media/{video_id}/{shard}/headlights")
    @app.get("/media/{video_id}/{shard}/lights")
    def headlights(request: Request, video_id: int, shard: str, window: int = Query(ge=0, le=2**31-1),
                   kind: Literal["headlight", "taillight", "all"] = "headlight"):
        store = request.app.state.store
        start = window * 10_000_000
        with store.connect() as db:
            return store.headlight_window(video_id, shard, start, start + 10_000_000, db, kind)

    return app


app = create_app()
