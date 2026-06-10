"""FastAPI REST API server."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from localens.config import Config, load_config
from localens.embedding import EmbeddingService
from localens.indexer import IndexingEngine, IndexJobAlreadyRunning
from localens.models import (
    HealthResponse,
    IndexJob,
    IndexRequest,
    IndexScanRequest,
    IndexScanResponse,
    SearchRequest,
    SearchResponse,
    StatsResponse,
)
from localens.search import IndexModelMismatch, SearchService
from localens.store import VectorStore, create_store
from localens.thumbnails import (
    generate_image_thumbnail,
    generate_pdf_thumbnail,
    generate_video_thumbnail,
)

logger = logging.getLogger(__name__)


class AppState:
    config: Config
    embedding: EmbeddingService
    store: VectorStore
    indexer: IndexingEngine
    search: SearchService


state = AppState()

app = FastAPI(title="Localens", version="0.1.0", description="Airgapped multimodal local file search")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_token(request: Request) -> None:
    """Verify bearer token if configured."""
    token = state.config.server.token
    if not token:
        return
    auth = request.headers.get("Authorization", "")
    if auth != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _is_safe_path(path: str) -> bool:
    """Verify a file path is inside an indexed directory and not a traversal attack."""
    resolved = os.path.realpath(path)
    for d in state.config.index.directories:
        d_resolved = os.path.realpath(os.path.expanduser(d))
        if resolved.startswith(d_resolved + os.sep) or resolved == d_resolved:
            return True
    return False


@app.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_id=state.config.model.id,
        dim=state.config.model.truncate_dim,
        doc_count=state.store.count(),
        indexing=state.indexer.is_indexing,
    )


@app.get("/stats", dependencies=[Depends(_check_token)])
async def stats() -> StatsResponse:
    s = state.store.stats()
    meta = state.store.get_metadata()
    return StatsResponse(
        model_id=state.config.model.id,
        dim=state.config.model.truncate_dim,
        total_docs=s["total_docs"],
        by_modality=s["by_modality"],
        index_size_bytes=s["index_size_bytes"],
        last_index_time=float(meta["last_index_time"]) if "last_index_time" in meta else None,
        failure_count=state.store.failure_count(),
    )


@app.post("/index/scan", dependencies=[Depends(_check_token)])
async def scan_index(body: IndexScanRequest | None = None) -> IndexScanResponse:
    if body is None:
        body = IndexScanRequest()
    try:
        return state.indexer.scan_index(
            paths=body.paths,
            min_files=body.min_files,
            max_files=body.max_files,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/index", dependencies=[Depends(_check_token)])
async def start_index(body: IndexRequest | None = None):
    if body is None:
        body = IndexRequest()
    try:
        job = state.indexer.start_index(
            paths=body.paths,
            full=body.full,
            min_files=body.min_files,
            max_files=body.max_files,
            confirm_large=body.confirm_large,
        )
    except IndexJobAlreadyRunning as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    def run():
        state.indexer.run_index(
            job.job_id,
            paths=body.paths,
            full=body.full,
            min_files=body.min_files,
            max_files=body.max_files,
            confirm_large=body.confirm_large,
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    return {"job_id": job.job_id}


@app.get("/index/{job_id}", dependencies=[Depends(_check_token)])
async def get_index_job(job_id: str):
    job = state.indexer.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/index/{job_id}/cancel", dependencies=[Depends(_check_token)])
async def cancel_index_job(job_id: str):
    job = state.indexer.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not state.indexer.cancel_job(job_id):
        return {"job_id": job_id, "state": job.state, "cancel_requested": job.cancel_requested}
    return {"job_id": job_id, "state": job.state, "cancel_requested": job.cancel_requested}


@app.post("/index/sweep", dependencies=[Depends(_check_token)])
async def sweep_index():
    deleted = state.indexer.sweep_deleted()
    return {"deleted": deleted}


@app.delete("/index", dependencies=[Depends(_check_token)])
async def clear_index(body: dict | None = None):
    if not body or not body.get("confirm"):
        raise HTTPException(status_code=400, detail="Must pass {\"confirm\": true}")
    state.store.clear()
    return {"status": "cleared"}


@app.post("/search", dependencies=[Depends(_check_token)])
async def search(req: SearchRequest) -> SearchResponse:
    n_set = sum([req.query is not None, req.query_file is not None, req.query_files is not None])
    if n_set != 1:
        raise HTTPException(status_code=422, detail="Exactly one of query, query_file, or query_files must be set")

    try:
        return state.search.search(
            query=req.query,
            query_file=req.query_file,
            query_files=req.query_files,
            modalities=req.modalities,
            top_k=req.top_k,
            min_score=req.min_score,
            dir=req.dir,
            group_by_file=req.group_by_file,
        )
    except IndexModelMismatch as e:
        raise HTTPException(status_code=412, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/search/upload", dependencies=[Depends(_check_token)])
async def search_upload(
    file: UploadFile = File(...),
    modalities: str = Query("text,image,audio,video,pdf"),
    top_k: int = Query(20),
    min_score: float = Query(0.0),
    dir: Optional[str] = Query(None),
    group_by_file: bool = Query(False),
):
    import tempfile
    suffix = Path(file.filename).suffix if file.filename else ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        mods = [m.strip() for m in modalities.split(",")]
        return state.search.search(
            query_file=tmp_path,
            modalities=mods,
            top_k=top_k,
            min_score=min_score,
            dir=dir,
            group_by_file=group_by_file,
        )
    finally:
        os.unlink(tmp_path)


@app.get("/file", dependencies=[Depends(_check_token)])
async def get_file(path: str = Query(...)):
    if not _is_safe_path(path):
        raise HTTPException(status_code=403, detail="Path not within indexed directories")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@app.get("/thumb", dependencies=[Depends(_check_token)])
async def get_thumb(
    path: str = Query(...),
    page: int = Query(0),
):
    if not _is_safe_path(path):
        raise HTTPException(status_code=403, detail="Path not within indexed directories")

    ext = Path(path).suffix.lower()
    thumb = None

    if ext in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".svg"):
        thumb = generate_image_thumbnail(state.config, path)
    elif ext in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"):
        thumb = generate_video_thumbnail(state.config, path)
    elif ext == ".pdf":
        thumb = generate_pdf_thumbnail(state.config, path, page)

    if thumb and os.path.isfile(thumb):
        return FileResponse(thumb, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Thumbnail not available")


@app.get("/failures", dependencies=[Depends(_check_token)])
async def get_failures():
    return state.store.get_failures()


UI_DIR = Path(__file__).parent / "ui"


def init_app(config: Config | None = None) -> FastAPI:
    """Initialize the application with config."""
    if config is None:
        config = load_config()

    state.config = config
    state.embedding = EmbeddingService(config)
    state.store = create_store(config)
    state.indexer = IndexingEngine(config, state.embedding, state.store)
    state.search = SearchService(config, state.embedding, state.store)

    state.embedding.load()

    if UI_DIR.exists():
        app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")

    @app.get("/")
    async def root():
        if (UI_DIR / "index.html").exists():
            return FileResponse(str(UI_DIR / "index.html"))
        return {"message": "Localens API", "docs": "/docs"}

    return app


def run_server(config: Config | None = None) -> None:
    """Start the server."""
    import uvicorn

    if config is None:
        config = load_config()

    init_app(config)

    import ipaddress
    try:
        addr = ipaddress.ip_address(config.server.host)
        is_loopback = addr.is_loopback
    except ValueError:
        is_loopback = config.server.host in ("localhost",)

    if not is_loopback:
        logger.warning("Binding to non-loopback address %s. Ensure server.token is set!", config.server.host)

    uvicorn.run(
        app,
        host=config.server.host,
        port=config.server.port,
        log_level="info",
    )
