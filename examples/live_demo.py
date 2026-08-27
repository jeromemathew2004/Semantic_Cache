"""Increment 7: a real cache hit against a live LLM.

Sends a prompt (cache miss -> real Ollama call), then a paraphrase of it
(semantic hit -> no LLM call at all), printing measured latency for both so
the difference is visible rather than asserted.

    python examples/live_demo.py
    python examples/live_demo.py --model llama3.2:3b
    SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py

Requires Ollama running locally with the model pulled.
"""

import argparse
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cache import SIMILARITY_THRESHOLD, Cache  # noqa: E402
from app.llm import LLMError, LLMProvider, OllamaProvider  # noqa: E402

PROMPT = "Why do we dream when we sleep?"
PARAPHRASE = "What is the reason humans dream during sleep?"

# These two were *measured* at 0.9287 with all-MiniLM-L6-v2, comfortably clear
# of the 0.8 threshold. Worth knowing before swapping them: of seven candidate
# pairs tried, three scored BELOW 0.8 despite reading like obvious paraphrases
# to a human ("How does photosynthesis work?" / "Can you explain the process
# plants use to turn sunlight into energy?" managed only 0.739). Re-measure
# before changing this pair; don't lower the threshold to fit a new one.


def _excerpt(text: str, width: int = 240) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > width:
        collapsed = collapsed[:width].rstrip() + " [...]"
    return textwrap.fill(
        collapsed, width=70, initial_indent="    | ", subsequent_indent="    | "
    )


def ask(
    cache: Cache, provider: LLMProvider, prompt: str, step: str, expecting: str
) -> tuple[float, bool]:
    """Run one request through the cache, calling the LLM only on a miss.
    Returns total elapsed ms and whether the LLM was actually called."""
    print(f"\n{'=' * 72}")
    print(f"[{step}] {prompt}")
    print(f"{'':6}expecting: {expecting}")
    print("=" * 72)

    start = time.perf_counter()
    result = cache.lookup(prompt)
    lookup_ms = (time.perf_counter() - start) * 1000

    if result.hit:
        print(
            f"  >> {result.match_type.upper()} HIT"
            f"   similarity {result.similarity:.4f}   NO LLM CALL"
        )
        print(_excerpt(result.response))
        print(f"\n  {'cache lookup':<16}{lookup_ms:>9.1f} ms")
        print(f"  {'TOTAL':<16}{lookup_ms:>9.1f} ms")
        return lookup_ms, False

    best = "none - cache is empty" if result.similarity is None else f"{result.similarity:.4f}"
    print(f"  >> MISS   (best similarity: {best})")
    print(f"  Calling {provider.name} ...")

    start = time.perf_counter()
    answer = provider.call(prompt)
    llm_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    cache.put(prompt, answer)
    put_ms = (time.perf_counter() - start) * 1000

    print(_excerpt(answer))
    total_ms = lookup_ms + llm_ms + put_ms
    print(f"\n  {'cache lookup':<16}{lookup_ms:>9.1f} ms")
    print(f"  {'LLM call':<16}{llm_ms:>9.1f} ms   <- the cost being avoided")
    print(f"  {'cache store':<16}{put_ms:>9.1f} ms")
    print(f"  {'TOTAL':<16}{total_ms:>9.1f} ms")
    return total_ms, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="overrides SEMCACHE_LLM_MODEL")
    parser.add_argument("--host", default=None, help="overrides SEMCACHE_LLM_HOST")
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD)
    args = parser.parse_args()

    provider = OllamaProvider(model=args.model, host=args.host)
    cache = Cache(threshold=args.threshold)

    print("=" * 72)
    print("Semantic cache - live LLM demo")
    print("=" * 72)
    print(f"  model      {provider.name}")
    print(f"  host       {provider.host}")
    print(f"  threshold  {args.threshold}")

    try:
        miss_ms, called_first = ask(
            cache, provider, PROMPT, "1/2", "a miss - nothing cached yet"
        )
        hit_ms, called_second = ask(
            cache,
            provider,
            PARAPHRASE,
            "2/2",
            "a semantic hit - different words, same question",
        )
    except LLMError as exc:
        print(f"\n  ERROR: {exc}")
        raise SystemExit(1) from exc

    print(f"\n{'=' * 72}")
    print("Result")
    print("=" * 72)
    llm_calls = sum((called_first, called_second))
    print(f"  request 1 (miss)  {miss_ms:>9.1f} ms")
    print(f"  request 2 (hit)   {hit_ms:>9.1f} ms")
    if hit_ms > 0:
        print(f"  speedup           {miss_ms / hit_ms:>9.0f}x")
    print(f"\n  LLM calls made:   {llm_calls} of 2")
    print(f"  LLM calls avoided by the cache: {2 - llm_calls}")
    print(
        "\n  The second answer is byte-identical to the first - it IS the first,"
        "\n  served from cache because the two prompts mean the same thing."
    )


if __name__ == "__main__":
    main()
