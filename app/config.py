"""Deployment configuration, and the factory that assembles a `Cache` from it.

Every value the project used to hardcode is reachable here through an
environment variable or a `.env` file. The module constants those settings
default to still exist in their own modules — a library class needs a sane
default when constructed directly, as `Cache()` is by the tests, the benchmark
and the demo — but nothing about a *deployment* now requires editing code.

Names are unchanged from what increments 7 and 11 already used:
`SEMCACHE_LLM_MODEL`, `SEMCACHE_LLM_HOST` and `SEMCACHE_POSTGRES_DSN` resolve to
the same fields they always did, because the `SEMCACHE_` prefix plus the field
name reproduces them exactly.
"""

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.cache import (
    DEFAULT_MAX_SIZE,
    DEFAULT_SNAPSHOT_PATH,
    SIMILARITY_THRESHOLD,
    Cache,
)
from app.embeddings import DEFAULT_EMBEDDING_MODEL
from app.llm import DEFAULT_HOST, DEFAULT_MODEL, DEFAULT_TIMEOUT_S

BackendName = Literal["memory", "postgres"]

# Mirrored from `app/postgres.py` rather than imported, because importing that
# module would pull `psycopg` into every process — the exact cost the lazy
# import in `build_backend` exists to avoid. `sentence_transformers` is a hard
# requirement so importing it here is fine; `psycopg` is optional, and optional
# dependencies get imported lazily. `tests/test_config.py` asserts these stay in
# step with the real defaults, so the duplication can't drift silently.
DEFAULT_POSTGRES_TABLE = "cache_entries"
DEFAULT_POSTGRES_DIMENSION = 384


class Settings(BaseSettings):
    """Reads `SEMCACHE_*` environment variables, falling back to `.env`.

    Deliberately *not* wrapped in an `lru_cache`d `get_settings()`. That is the
    common FastAPI pattern, and it freezes the environment at first call — the
    same footgun avoided in `app/llm.py`, where caching a provider would have
    made a later `SEMCACHE_LLM_MODEL` change silently ignored. Constructing
    `Settings()` is cheap; do it where it is needed.
    """

    model_config = SettingsConfigDict(
        env_prefix="SEMCACHE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- matching
    threshold: float = Field(default=SIMILARITY_THRESHOLD, ge=0.0, le=1.0)
    max_size: int = Field(default=DEFAULT_MAX_SIZE, ge=1)
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    # -- storage
    backend: BackendName = "memory"
    snapshot_path: Path | None = None
    postgres_dsn: str | None = None
    postgres_table: str = DEFAULT_POSTGRES_TABLE
    postgres_dimension: int = Field(default=DEFAULT_POSTGRES_DIMENSION, ge=1)

    # -- llm (used by examples, not by the service itself)
    llm_model: str = DEFAULT_MODEL
    llm_host: str = DEFAULT_HOST
    llm_timeout: float = Field(default=DEFAULT_TIMEOUT_S, gt=0)

    @field_validator("snapshot_path", "postgres_dsn", mode="before")
    @classmethod
    def _empty_string_means_unset(cls, value):
        """Treat `SEMCACHE_SNAPSHOT_PATH=` as "not set" rather than as a path.

        Environment variables have no null: setting one to the empty string is
        the natural way to express "off", and in compose files it is often the
        only way. Without this, `Path("")` becomes `Path(".")` — a real path
        pointing at the working directory — and the service tries to load a
        snapshot from a directory. That is exactly how the first `docker
        compose up` of this project behaved.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        # Fail at startup with something actionable, rather than on the first
        # request with a confusing connection error.
        if self.backend == "postgres" and not self.postgres_dsn:
            raise ValueError(
                "backend='postgres' requires SEMCACHE_POSTGRES_DSN to be set"
            )
        return self

    @property
    def effective_snapshot_path(self) -> Path | None:
        """Where to write the JSON snapshot, or None to skip it.

        Snapshotting a Postgres-backed cache is wasted work — the database is
        already durable, and the snapshot would silently cap the cache at
        whatever fits in one file. So it defaults on for the in-memory backend
        and off for Postgres, while an explicit `SEMCACHE_SNAPSHOT_PATH` wins
        either way.
        """
        if self.snapshot_path is not None:
            return self.snapshot_path
        return DEFAULT_SNAPSHOT_PATH if self.backend == "memory" else None


def build_backend(settings: Settings):
    """Construct the configured `StorageBackend`."""
    if settings.backend == "postgres":
        # Imported inside the branch on purpose. A module-level import would
        # pull `psycopg` into every process that never touches Postgres, via
        # app.main -> app.config, undoing the import-cost work that put
        # `PostgresBackend` in its own module. There's a test asserting
        # `psycopg` stays out of sys.modules for the memory backend.
        from app.postgres import PostgresBackend

        return PostgresBackend(
            dsn=settings.postgres_dsn,
            dimension=settings.postgres_dimension,
            table=settings.postgres_table,
        )

    from app.storage import InMemoryBackend

    return InMemoryBackend()


def build_cache(settings: Settings | None = None) -> Cache:
    """Assemble a `Cache` from configuration — the one place that decides which
    backend, embedder, threshold and capacity a running service uses."""
    settings = settings or Settings()

    # The shared singleton is reused when the configured model is the default,
    # so the many `Cache()` instances a test session builds don't reload
    # weights. A non-default model gets its own instance, since the singleton
    # can only hold one and silently returning the wrong model would be the
    # kind of failure that produces plausible nonsense rather than an error.
    from app.embeddings import SentenceTransformerEmbedder, get_default_embedder

    if settings.embedding_model == DEFAULT_EMBEDDING_MODEL:
        embedder = get_default_embedder()
    else:
        embedder = SentenceTransformerEmbedder(settings.embedding_model)

    return Cache(
        embedder=embedder,
        threshold=settings.threshold,
        max_size=settings.max_size,
        backend=build_backend(settings),
    )


def describe(settings: Settings) -> str:
    """One-line summary for startup logs, with the DSN password redacted."""
    dsn = settings.postgres_dsn
    if dsn and "@" in dsn:
        scheme, _, rest = dsn.partition("://")
        dsn = f"{scheme}://***@{rest.split('@', 1)[1]}"
    parts = [
        f"backend={settings.backend}",
        f"threshold={settings.threshold}",
        f"max_size={settings.max_size}",
        f"model={settings.embedding_model}",
        f"snapshot={settings.effective_snapshot_path or 'disabled'}",
    ]
    if settings.backend == "postgres":
        parts.append(f"dsn={dsn}")
    return "  ".join(parts)


if __name__ == "__main__":  # pragma: no cover - convenience for `python -m app.config`
    try:
        print(describe(Settings()))
    except Exception as exc:  # noqa: BLE001 - surface config errors plainly
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
