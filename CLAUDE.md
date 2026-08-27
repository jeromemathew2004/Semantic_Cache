# Semantic Cache — Learning Project

## Goal

Semantic prompt cache for LLM inference (Python, FastAPI). This is a learning
project — I want to understand every piece, not just have it work. Ties into
existing projects: mini-vllm (inference engine), PaperLab (RAG/retrieval).

## Workflow rules

- Implement ONE increment at a time from the plan below. Never jump ahead
  or bundle multiple increments into one change.
- Before writing code, explain your plan in plain language and wait for
  my confirmation.
- Keep v1 deliberately simple: no HNSW, no distributed replication, no
  multi-tenant isolation. Brute-force cosine similarity is fine for v1.
- If I ask "why" about a design choice, give the real tradeoff, not just
  a justification for what you already built.
- After implementing each increment, update the docs described below
  (build-log.md, decisions.md, concepts/ if a new theory topic came up,
  architecture.md) without being asked or reminded — this is part of
  finishing the increment, not a separate step.

## Build plan

1. FastAPI skeleton + exact-match in-memory cache
2. Embeddings + brute-force cosine similarity
3. LRU eviction (implement with OrderedDict, don't import a cache lib)
4. Stats endpoint (hit rate, latency, evictions)
5. Persistence (JSON snapshot on shutdown/reload)
6. Real workload benchmark script (measured hit rate, not estimated)
7. Integration with PaperLab or a live LLM call
8. README + docs polish

## Phase 2 (after increment 8): production-ready refactor

Goal: make this usable and extensible by other people, not just a
learning project for me. Once the 8-increment v1 plan is complete and
committed as the resume-ready version, begin this phase as new,
separately-tracked increments:

9. Define StorageBackend and EmbeddingProvider as abstract interfaces
   (Python Protocol or ABC). Refactor Cache to depend on these
   interfaces instead of directly on OrderedDict / SentenceTransformerEmbedder.
   This is a refactor, not a rewrite — existing behavior and all
   existing tests must keep passing unchanged.
10. Implement InMemoryBackend as the reference implementation of
    StorageBackend, wrapping the existing OrderedDict logic.
11. Implement a Postgres + pgvector backend as the production-grade
    StorageBackend, including HNSW/IVFFlat indexing.
12. Move config (max_size, similarity threshold, backend choice,
    connection strings) to environment variables / a config file —
    no more hardcoded constants.
13. Docker Compose bundling the cache service + a pgvector-enabled
    Postgres container, so `docker compose up` gets a fully working
    stack.
14. GitHub Actions CI running the full pytest suite on every PR.
15. CONTRIBUTING.md documenting how to add a new StorageBackend or
    EmbeddingProvider, referencing InMemoryBackend as the pattern
    to follow.
16. examples/ folder with runnable integration scripts (OpenAI, a
    local model via Ollama, and the pgvector backend).
17. MIT license, README rewrite to document both backends and the
    Quickstart / wrapper-integration pattern already discussed.

Design notes for most of the above already exist in docs/future-work/ —
that directory is the reasoning, this list is the sequence.

## Docs

- docs/build-log.md — dated entry after each increment: what, why, what I learned
- docs/concepts/ — one file per new theory topic (cosine similarity, LRU, etc.)
- docs/decisions.md — design tradeoffs as they're made, one paragraph each
- docs/architecture.md — living reference of every Python file in the
  project: path + one-line purpose, key classes/functions explained in
  plain language (why, not just signature), how it connects to other
  files, anything non-obvious. Update after any increment that adds,
  removes, or meaningfully changes a file — rewrite the relevant
  section, don't just note that it changed.

## Scope discipline

docs/future-work/ is a roadmap, not a backlog. Do not implement anything
from it unless I explicitly say "start implementing [X] from future-work."
The 8-increment plan above is the only thing in active development.

Phase 2 above is likewise a roadmap, not active work. Do not begin any
Phase 2 increment until I explicitly say "start Phase 2" or name a
specific increment from it. Increments 6-8 of the original plan remain
the only active work until then.

While working through increments 6-8: if a current design decision would
make the future StorageBackend/EmbeddingProvider refactor significantly
harder later — e.g. something that couldn't be abstracted behind an
interface without a breaking change — flag it in docs/decisions.md now
rather than silently building around it. Don't change anything because of
this. Just flag it.
