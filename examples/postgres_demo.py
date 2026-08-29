"""The cache outliving the process that filled it.

`live_demo.py` shows a hit *within* one run. This shows the thing
that actually justifies a database backend: run this script, stop
it, run it again, and the second run answers from entries a
*previous process* wrote — with no model call and no warm-up.

    docker compose up -d db          # or any Postgres with pgvector
    python examples/postgres_demo.py     # populates, calls the model
    python examples/postgres_demo.py     # serves from what run 1 stored

The in-memory backend cannot do this. Its JSON snapshot comes
closest, but it is written on graceful shutdown only, so a
SIGKILL loses everything since startup — see
`docs/future-work/storage.md`.

Needs Ollama running for the first run only. The second run
should not reach it at all, which is the point.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cache import Cache  # noqa: E402
from app.llm import LLMError, OllamaProvider  # noqa: E402
from app.postgres import PostgresBackend  # noqa: E402

DEFAULT_DSN = "postgresql://postgres:semcache@localhost:5433/semcache"

# Deliberately a paraphrase, not a repeat: an exact-match cache would
# serve the second one too, and prove nothing about the embeddings.
PROMPT = "Why do we dream when we sleep?"
PARAPHRASE = "What is the reason humans dream during sleep?"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=DEFAULT_DSN)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="empty the table first, to see run 1 again",
    )
    args = parser.parse_args()

    print(f"database : {args.dsn.split('@')[-1]}")

    try:
        backend = PostgresBackend(dsn=args.dsn, table="demo_cache")
    except Exception as exc:  # noqa: BLE001 - the message is the point
        print(f"\nCould not open the database: {exc}")
        print("Is it running?  docker compose up -d db")
        return 1

    if args.reset:
        backend.clear()
        print("table   : cleared")

    cache = Cache(backend=backend)
    print(f"entries  : {cache.size} already stored\n")

    for label, prompt in (("prompt   ", PROMPT), ("paraphrase", PARAPHRASE)):
        start = time.perf_counter()
        result = cache.lookup(prompt)
        elapsed_ms = (time.perf_counter() - start) * 1000

        if result.hit:
            print(f"{label}: HIT ({result.match_type}, {elapsed_ms:.1f} ms)")
            if result.match_type == "semantic":
                print(f"            similarity {result.similarity:.4f}")
            print(f"            {result.response[:70]}")
            continue

        print(f"{label}: MISS ({elapsed_ms:.1f} ms) - calling the model")
        try:
            response = OllamaProvider().call(prompt)
        except LLMError as exc:
            print(f"\n{exc}")
            return 1
        cache.put(prompt, response)
        print(f"            {response[:70]}")

    print(f"\nentries {cache.size} entries, {cache.hits}/{cache.misses} hit/miss")
    print("\nRun it again - both should be hits, from this process's rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
