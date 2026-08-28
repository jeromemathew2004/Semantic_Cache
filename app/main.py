import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from app.cache import Cache, LatencyStats
from app.config import Settings, build_cache, describe

logger = logging.getLogger(__name__)

# uvicorn configures its own loggers but leaves the root logger without a
# handler, so application INFO messages are dropped — including the startup
# configuration summary, which is precisely what you want to see first in a
# container's logs. `basicConfig` is a no-op when handlers already exist, so
# this defers to any logging setup a host application has already done.
logging.basicConfig(
    level=logging.INFO, format="%(levelname)s:     %(name)s - %(message)s"
)

# Built from the environment rather than hardcoded, so which backend, threshold
# and capacity a deployment runs with is a config change (see app/config.py).
# With no environment set, this reproduces exactly what `Cache()` did before:
# in-memory backend, threshold 0.8, capacity 1000.
settings = Settings()
cache: Cache = build_cache(settings)
SNAPSHOT_PATH = settings.effective_snapshot_path


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Reload the cache on startup, write it back on shutdown.

    `SNAPSHOT_PATH` is None when snapshotting is off — which is the default for
    the Postgres backend, since the database is already durable and a snapshot
    would be wasted work that also caps the cache at whatever fits in a file.

    Note the limitation for the in-memory backend: the shutdown half only runs
    on a *graceful* stop. A SIGKILL, an OOM kill, or a crash loses everything
    written since the process started — see `docs/future-work/storage.md` for
    what closing that gap (write-ahead logging) would involve.
    """
    logger.info("semantic cache starting: %s", describe(settings))
    if SNAPSHOT_PATH is not None:
        cache.load_snapshot(SNAPSHOT_PATH)
    yield
    if SNAPSHOT_PATH is not None:
        cache.save_snapshot(SNAPSHOT_PATH)


app = FastAPI(lifespan=lifespan)


class StoreRequest(BaseModel):
    prompt: str
    response: str


class LookupRequest(BaseModel):
    prompt: str


class LookupResponse(BaseModel):
    hit: bool
    response: str | None
    match_type: Literal["exact", "semantic"] | None
    similarity: float | None


class LatencyStatsResponse(BaseModel):
    count: int
    mean_ms: float | None


class LatencyBreakdown(BaseModel):
    overall: LatencyStatsResponse
    exact: LatencyStatsResponse
    semantic: LatencyStatsResponse
    miss: LatencyStatsResponse


class StatsResponse(BaseModel):
    size: int
    max_size: int
    hits: int
    misses: int
    hit_rate: float
    evictions: int
    latency: LatencyBreakdown


@app.put("/cache")
def store(request: StoreRequest) -> dict[str, bool]:
    cache.put(request.prompt, request.response)
    return {"stored": True}


@app.post("/cache/lookup")
def lookup(request: LookupRequest) -> LookupResponse:
    result = cache.lookup(request.prompt)
    return LookupResponse(
        hit=result.hit,
        response=result.response,
        match_type=result.match_type,
        similarity=result.similarity,
    )


def _latency(stats: LatencyStats) -> LatencyStatsResponse:
    return LatencyStatsResponse(count=stats.count, mean_ms=stats.mean_ms)


@app.get("/stats")
def stats() -> StatsResponse:
    return StatsResponse(
        size=cache.size,
        max_size=cache.max_size,
        hits=cache.hits,
        misses=cache.misses,
        hit_rate=cache.hit_rate,
        evictions=cache.evictions,
        latency=LatencyBreakdown(
            overall=_latency(cache.overall_latency),
            **{name: _latency(stats) for name, stats in cache.latency.items()},
        ),
    )
