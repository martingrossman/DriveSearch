from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

import anyio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response

from .config import DEFAULT_FPS, MAX_FPS, MIN_FPS, MODEL, STATIC
from .encoder import Encoder
from .indexer import index_library
from .search import search
from .store import Store

log = logging.getLogger(__name__)


class IndexRequest(BaseModel):
    fps: float = Field(default=DEFAULT_FPS, ge=MIN_FPS, le=MAX_FPS)
    force: bool = False
    detector_mode: Literal["single", "fog"] | None = None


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
                if self.frame is not None:
                    path = folder / f"{self.frame}.jpg"
                    mime = "image/jpeg"
                else:
                    path = folder / "playback.mp4" if row["proxy_bytes"] else self.store.source(row)
                    mime = "video/mp4"
                if path and path.is_file():
                    response = FileResponse(path, media_type=mime)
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
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status(request: Request):
        state = request.app.state
        store = state.store
        return {
            "stats": store.stats(), "progress": store.read_progress(),
            "source_file": store.single_file.relative_to(store.videos).as_posix() if store.single_file else None,
            "device": state.encoder.device, "model": MODEL, "default_fps": DEFAULT_FPS,
            "supports_fog_detector": True,
            "supports_headlights": True,
            "supports_taillights": True,
        }

    @app.get("/api/search")
    def query(request: Request, q: str = Query(min_length=1, max_length=400),
              limit: int = Query(default=24, ge=1, le=60), minimum: float | None = Query(default=None, ge=-1, le=1),
              include_likely: bool = False):
        if not q.strip():
            raise HTTPException(422, "Enter a search phrase.")
        state = request.app.state
        try:
            return search(state.store, state.encoder, q.strip(), limit, minimum, include_likely=include_likely)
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
                    index_library(state.store, state.encoder, options.fps, batch_size=24,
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
