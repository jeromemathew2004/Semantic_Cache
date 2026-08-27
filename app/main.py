from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from app.cache import DEFAULT_SNAPSHOT_PATH, Cache, LatencyStats

cache = Cache()
SNAPSHOT_PATH = DEFAULT_SNAPSHOT_PATH


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Reload the cache on startup, write it back on shutdown.

    Note the limitation: the shutdown half only runs on a *graceful* stop.
    A SIGKILL, an OOM kill, or a crash loses everything written since the
    process started — see `docs/future-work/storage.md` for what closing that
    gap (write-ahead logging) would involve.
    """
    cache.load_snapshot(SNAPSHOT_PATH)
    yield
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
