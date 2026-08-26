# Cosine similarity

## The problem it solves

An embedding model turns text into a vector of numbers (for
`all-MiniLM-L6-v2`, 384 of them) such that texts with similar *meaning*
end up as vectors that point in similar *directions*. To decide whether
two prompts are "close enough" to treat as the same cache entry, we need
a single number measuring how similar two vectors are.

## Why direction, not distance

The obvious first idea is Euclidean distance — treat the vectors as
points and measure the straight-line distance between them. The problem:
embedding models don't guarantee anything about vector *length*, only
*direction*. A longer sentence can produce a vector with a larger
magnitude than a shorter, near-synonymous one, even though they mean
almost the same thing — Euclidean distance would penalize that
difference in length as if it were a difference in meaning. Cosine
similarity sidesteps this by ignoring magnitude entirely and measuring
only the angle between two vectors.

## The formula

For vectors `a` and `b`:

```
cosine_similarity(a, b) = (a · b) / (‖a‖ × ‖b‖)
```

- `a · b` is the dot product: multiply each pair of matching components
  and sum the results. It grows when `a` and `b` point in similar
  directions with large components in the same places, shrinks toward
  zero as they become unrelated, and goes negative if they point in
  broadly opposite directions.
- `‖a‖` and `‖b‖` are the vectors' magnitudes (Euclidean norm — the
  square root of the sum of squared components). Dividing by both norms
  cancels out each vector's length, leaving only the angle between them.

The result always falls in `[-1, 1]`: `1` means the vectors point in
exactly the same direction (as similar as possible), `0` means they're
orthogonal (unrelated), and `-1` means they point in exactly opposite
directions. In practice, embeddings from the same model on natural-
language text rarely go very negative — most pairs land somewhere in
`[0, 1]`.

`app/embeddings.py`'s `cosine_similarity` implements this formula
directly with `numpy` (`np.dot` for the dot product, `np.linalg.norm`
for the magnitudes) rather than calling a library's built-in cosine
distance function, so the mechanism stays visible rather than hidden
behind an API call.

## Why "brute-force"

Given a query embedding and a store of `n` cached embeddings, the only
way to find the best match without extra structure is to compute the
similarity against every single one and keep the best score — an `O(n)`
scan (`app/cache.py`'s `Cache.lookup`). This is what "brute-force" means
here: no index, no approximation, just a linear pass. It's the right
choice for a v1 cache with a small number of entries (per `CLAUDE.md`:
"Brute-force cosine similarity is fine for v1"), and it's also the
baseline that later, faster approaches (like HNSW, explicitly out of
scope for this project) exist to speed up — a full scan being "correct
but slow at scale" is precisely the problem those data structures are
built to solve.
