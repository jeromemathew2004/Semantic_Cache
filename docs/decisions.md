# Decisions

## Exact-match key comparison, no normalization (2026-08-24)

Increment 1's cache keys are compared byte-for-byte — no whitespace
trimming, no case-folding. The alternative considered was normalizing
prompts (trim + lowercase) before keying, which would let semantically
identical prompts like `"Hello"` and `"hello "` collide and hit. Rejected
for v1 to keep the increment's scope to exactly "exact match" and avoid
guessing at a normalization rule before real workload data (increment 6)
shows whether it would even matter. Worth revisiting if the benchmark
shows a lot of near-duplicate misses.

## Overwrite on duplicate PUT (2026-08-24)

Storing a prompt that's already cached silently overwrites the old
response rather than erroring or no-oping. This matches standard PUT
(idempotent "set this resource's value") semantics and avoids needing a
separate update endpoint later.

## Embedding source: local sentence-transformers over an API or a toy vector (2026-08-26)

Three real options for turning a prompt into a vector: a local
`sentence-transformers` model (`all-MiniLM-L6-v2`), a hosted embeddings
API (e.g. OpenAI `text-embedding-3-small`), or a dependency-free toy
vector (e.g. hashed bag-of-words). Chose local `sentence-transformers`.
The API route is more realistic for a "production" cache in front of a
hosted LLM, but it adds a per-request network call, a per-call cost, and
an API key dependency that would complicate every test run (mock vs.
live key). The toy vector has zero dependencies and is fully
deterministic, but wouldn't carry real semantic meaning — a test
asserting "capital of France" paraphrases score higher than unrelated
prompts would be meaningless with hashed bag-of-words vectors, and
proving the matching logic actually works is the point of this
increment. Local `sentence-transformers` gives genuine semantic vectors
with no network dependency at request time, at the cost of a heavy
install (`torch`) and a one-time model download.

## Similarity threshold: 0.8, treated as a placeholder (2026-08-26)

`SIMILARITY_THRESHOLD = 0.8` in `app/cache.py` is a guess, not a tuned
value — chosen because it comfortably separates the paraphrase pairs
and unrelated pairs used in this increment's tests, not because 0.8 is
known to be correct for real traffic. Real tuning happens in increment 6
(benchmark against real workload data with measured hit rate). Exposed
as a `Cache.__init__` parameter so it's easy to override per-instance
without a config system, which would be premature before there's data
to tune against.

## Two-tier lookup: exact dict fast path before brute-force cosine scan (2026-08-26)

`Cache.lookup` checks the exact-match dict before falling back to a
brute-force cosine-similarity scan, even though the scan alone would
still find an identical repeated prompt (self-similarity is 1.0 or
extremely close to it). The fast path exists purely for cost: it skips
the embedding-model inference call and the O(n) scan entirely for any
prompt seen verbatim before. Rejected alternative: always embed and
scan, which is simpler (one code path) but pays the embedding cost on
every single lookup, including exact repeats — and exact repeats are
presumably the common case for a cache.

## Embedder is injectable via a protocol, not called directly (2026-08-26)

`Cache` depends on an `Embedder` protocol (`embed(text) -> np.ndarray`)
rather than importing and calling `sentence-transformers` functions
directly. The alternative — `Cache` hardcoding calls to the
`SentenceTransformerEmbedder` — is less code today, but this project's
own goal list includes swapping in a different embedding source later
(a different model, an API-based one, eventually mini-vllm in increment
7), and revisiting `Cache`'s internals for that swap would risk touching
the matching logic that's supposed to stay stable. The injection point
is a single-method protocol, not a config system or plugin registry —
enough indirection to make the swap a new class, not a rewrite, without
building machinery nothing has asked for yet.
