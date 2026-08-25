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
