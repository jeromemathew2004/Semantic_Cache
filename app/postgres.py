"""A `StorageBackend` backed by Postgres with the pgvector extension.

Deliberately a separate module from `app/storage.py`. That module is imported by
`app/cache.py` on every run and was cut to a 220 ms import in the
`app/similarity.py` split; putting `psycopg` in it would undo that for everyone
who never touches Postgres. The same lesson as before — a module boundary should
follow the dependency, not the topic.

Synchronous, per the increment 9 decision: `psycopg` 3 ships a capable sync
client and FastAPI runs sync handlers in a threadpool, so nothing here needs to
be a coroutine.
"""

import os
from collections.abc import Iterable, Iterator

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from app.storage import CacheEntry, SearchHit

DEFAULT_DIMENSION = 384
DEFAULT_TABLE = "cache_entries"


def _to_array(value) -> np.ndarray:
    """Normalise whatever pgvector hands back into a float32 ndarray.

    Current versions return a `pgvector.vector.Vector`; older ones returned a
    numpy array directly. Handling both keeps this working across versions
    rather than pinning one. The dtype is pinned for the same reason as in
    `Cache.load_snapshot` — a mix of float32 and float64 vectors wastes memory
    and makes scores differ in the last decimals by provenance.
    """
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.asarray(value, dtype=np.float32)


class PostgresBackend:
    """Stores entries in a Postgres table with an HNSW index over the vectors.

    **Why a sequence for recency rather than a timestamp.** The obvious design
    is `last_used_at timestamptz DEFAULT now()`, and it is subtly wrong: `now()`
    returns *transaction* start time, so several writes inside one transaction
    receive identical values, and even across transactions clock resolution can
    tie. Recency ordering then becomes ambiguous, and LRU eviction picks
    arbitrarily among the tied rows. A dedicated sequence is strictly monotonic
    regardless of clock or transaction boundaries. `bigserial` won't do either,
    since it only advances on insert and `touch()` has to bump an existing row.

    **Why HNSW rather than IVFFlat.** IVFFlat must be trained on rows that
    already exist, so building it on an empty cache produces a poor index that
    stays poor until rebuilt — a bad fit for a store that starts empty and
    churns constantly. HNSW needs no training and handles incremental inserts.

    Note that HNSW is *approximate*: at scale `search()` may not return the true
    nearest neighbour, which is a real behavioural difference from
    `InMemoryBackend`. Postgres only uses the index once the table is large
    enough to warrant it, so small caches get exact results by falling back to a
    sequential scan.
    """

    def __init__(
        self,
        dsn: str | None = None,
        dimension: int = DEFAULT_DIMENSION,
        table: str = DEFAULT_TABLE,
        connection: psycopg.Connection | None = None,
    ) -> None:
        self.dimension = dimension
        self.table = table
        self.dsn = dsn or os.getenv("SEMCACHE_POSTGRES_DSN")
        if connection is None and not self.dsn:
            raise ValueError(
                "No Postgres DSN: pass dsn=... or set SEMCACHE_POSTGRES_DSN."
            )
        self._conn = connection or psycopg.connect(self.dsn, autocommit=True)
        self._seq = f"{table}_recency_seq"
        self._ensure_schema()

    # -- schema ------------------------------------------------------------

    def _ensure_schema(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"CREATE SEQUENCE IF NOT EXISTS {self._seq}")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    key       text   PRIMARY KEY,
                    response  text   NOT NULL,
                    embedding vector({self.dimension}) NOT NULL,
                    recency   bigint NOT NULL
                )
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self.table}_embedding_hnsw
                ON {self.table} USING hnsw (embedding vector_cosine_ops)
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_recency_idx "
                f"ON {self.table} (recency)"
            )
        # Must come after CREATE EXTENSION: registering the adapter looks up
        # the `vector` type OID, which doesn't exist until the extension does.
        register_vector(self._conn)

    # -- StorageBackend ----------------------------------------------------

    def get(self, key: str) -> CacheEntry | None:
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT response, embedding FROM {self.table} WHERE key = %s",
                (key,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return CacheEntry(response=row[0], embedding=_to_array(row[1]))

    def put(self, key: str, entry: CacheEntry) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self.table} (key, response, embedding, recency)
                VALUES (%s, %s, %s, nextval('{self._seq}'))
                ON CONFLICT (key) DO UPDATE SET
                    response  = EXCLUDED.response,
                    embedding = EXCLUDED.embedding,
                    recency   = nextval('{self._seq}')
                """,
                (key, entry.response, entry.embedding),
            )

    def touch(self, key: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                f"UPDATE {self.table} SET recency = nextval('{self._seq}') "
                f"WHERE key = %s",
                (key,),
            )
            # An UPDATE matching nothing is silently fine in SQL. The contract
            # says otherwise, so the rowcount has to be checked explicitly.
            if cur.rowcount == 0:
                raise KeyError(key)

    def evict_oldest(self) -> str | None:
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                DELETE FROM {self.table}
                WHERE key = (SELECT key FROM {self.table} ORDER BY recency LIMIT 1)
                RETURNING key
                """
            )
            row = cur.fetchone()
        return None if row is None else row[0]

    def search(self, vector: np.ndarray) -> SearchHit | None:
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT key, response, embedding, 1 - (embedding <=> %s) AS similarity
                FROM {self.table}
                ORDER BY embedding <=> %s, recency
                LIMIT 1
                """,
                (vector, vector),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return SearchHit(
            key=row[0],
            entry=CacheEntry(
                response=row[1], embedding=_to_array(row[2])
            ),
            similarity=float(row[3]),
        )

    def items(self) -> Iterator[tuple[str, CacheEntry]]:
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT key, response, embedding FROM {self.table} ORDER BY recency"
            )
            rows = cur.fetchall()
        return iter(
            (
                row[0],
                CacheEntry(response=row[1], embedding=_to_array(row[2])),
            )
            for row in rows
        )

    def restore(self, entries: Iterable[tuple[str, CacheEntry]]) -> None:
        pairs = list(entries)
        with self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table}")
            if pairs:
                cur.executemany(
                    f"""
                    INSERT INTO {self.table} (key, response, embedding, recency)
                    VALUES (%s, %s, %s, nextval('{self._seq}'))
                    """,
                    [(key, e.response, e.embedding) for key, e in pairs],
                )

    def clear(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table}")

    def close(self) -> None:
        self._conn.close()

    # -- mapping protocol --------------------------------------------------

    def __len__(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self.table}")
            return cur.fetchone()[0]

    def __contains__(self, key: str) -> bool:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT 1 FROM {self.table} WHERE key = %s", (key,))
            return cur.fetchone() is not None

    def __getitem__(self, key: str) -> CacheEntry:
        entry = self.get(key)
        if entry is None:
            raise KeyError(key)
        return entry
