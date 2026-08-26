from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from app.cache import Cache

app = FastAPI()
cache = Cache()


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


class StatsResponse(BaseModel):
    size: int
    hits: int
    misses: int
    hit_rate: float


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


@app.get("/stats")
def stats() -> StatsResponse:
    return StatsResponse(
        size=cache.size,
        hits=cache.hits,
        misses=cache.misses,
        hit_rate=cache.hit_rate,
    )
