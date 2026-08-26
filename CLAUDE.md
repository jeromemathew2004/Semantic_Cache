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
