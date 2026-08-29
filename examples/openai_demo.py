"""The cache in front of a hosted API, where a hit is money saved.

Same shape as `live_demo.py`, but against OpenAI rather than a
local model — so a miss costs a network round trip *and* tokens,
and a hit costs neither.

    export OPENAI_API_KEY=sk-...
    python examples/openai_demo.py
    SEMCACHE_OPENAI_MODEL=gpt-4o python examples/openai_demo.py

**This script has never been run against the real API.** There is
no API key on the development machine, so `OpenAIProvider` is
verified only against a stub transport in `tests/test_openai.py`.
That covers the request shape and the error handling; it does not
cover a wrong assumption about what OpenAI actually returns. If it
breaks, that is why — see `docs/build-log.md`.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cache import Cache  # noqa: E402
from app.llm import LLMError  # noqa: E402
from app.openai import OpenAIProvider  # noqa: E402

PROMPT = "Why do we dream when we sleep?"
PARAPHRASES = (
    "What is the reason humans dream during sleep?",
    "Why does the brain produce dreams while we're asleep?",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    provider = OpenAIProvider(model=args.model)
    cache = Cache()

    print(f"model : {provider.name}\n")

    start = time.perf_counter()
    result = cache.lookup(PROMPT)
    assert not result.hit
    try:
        response = provider.call(PROMPT)
    except LLMError as exc:
        print(f"{exc}\n")
        return 1
    cache.put(PROMPT, response)
    miss_ms = (time.perf_counter() - start) * 1000

    print(f"MISS  {miss_ms:8.1f} ms   {PROMPT}")
    print(f"      {' ' * 11}{response[:66]}\n")

    for paraphrase in PARAPHRASES:
        start = time.perf_counter()
        result = cache.lookup(paraphrase)
        elapsed_ms = (time.perf_counter() - start) * 1000

        if not result.hit:
            print(f"MISS  {elapsed_ms:8.1f} ms   {paraphrase}")
            print(f"      {' ' * 11}best similarity {result.similarity:.4f}\n")
            continue

        print(f"HIT   {elapsed_ms:8.1f} ms   {paraphrase}")
        print(f"      {' ' * 11}similarity {result.similarity:.4f}\n")

    print(f"{miss_ms / max(elapsed_ms, 0.001):.0f}x faster on the last one,")
    print("and the API calls avoided cost nothing at all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
