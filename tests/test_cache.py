from app.cache import Cache

CAPITAL_PROMPT = "What is the capital of France?"
CAPITAL_PARAPHRASE = "What's the capital city of France?"
UNRELATED_PROMPT = "How do I bake a chocolate cake?"


def test_put_then_lookup_exact_match_returns_stored_response():
    cache = Cache()
    cache.put("hello", "world")
    result = cache.lookup("hello")
    assert result.hit is True
    assert result.response == "world"
    assert result.match_type == "exact"
    assert result.similarity == 1.0


def test_lookup_on_empty_cache_is_miss_with_no_similarity():
    cache = Cache()
    result = cache.lookup("nope")
    assert result.hit is False
    assert result.response is None
    assert result.match_type is None
    assert result.similarity is None


def test_lookup_exact_match_counts_hit():
    cache = Cache()
    cache.put("hello", "world")
    cache.lookup("hello")
    assert cache.hits == 1
    assert cache.misses == 0


def test_lookup_miss_counts_miss():
    cache = Cache()
    cache.put(CAPITAL_PROMPT, "Paris")
    cache.lookup(UNRELATED_PROMPT)
    assert cache.hits == 0
    assert cache.misses == 1


def test_put_overwrites_existing_key():
    cache = Cache()
    cache.put("hello", "world")
    cache.put("hello", "updated")
    assert cache.lookup("hello").response == "updated"


def test_hit_rate_is_zero_with_no_lookups():
    cache = Cache()
    assert cache.hit_rate == 0.0


def test_hit_rate_reflects_mixed_hits_and_misses():
    cache = Cache()
    cache.put("a", "1")
    cache.lookup("a")  # hit
    cache.lookup("a")  # hit
    cache.lookup("b")  # miss
    assert cache.hit_rate == 2 / 3


def test_size_reflects_distinct_prompts():
    cache = Cache()
    cache.put("a", "1")
    cache.put("b", "2")
    cache.put("a", "3")  # overwrite, not a new entry
    assert cache.size == 2


def test_semantic_match_hits_on_paraphrase():
    cache = Cache()
    cache.put(CAPITAL_PROMPT, "Paris")
    result = cache.lookup(CAPITAL_PARAPHRASE)
    assert result.hit is True
    assert result.response == "Paris"
    assert result.match_type == "semantic"
    assert result.similarity >= cache.threshold


def test_semantic_miss_on_unrelated_prompt():
    cache = Cache()
    cache.put(CAPITAL_PROMPT, "Paris")
    result = cache.lookup(UNRELATED_PROMPT)
    assert result.hit is False
    assert result.response is None
    assert result.match_type is None
    # best similarity found is still reported, just below threshold
    assert result.similarity is not None
    assert result.similarity < cache.threshold


def test_eviction_removes_least_recently_used_entry():
    cache = Cache(max_size=2)
    cache.put("a", "1")
    cache.put("b", "2")
    cache.put("c", "3")  # over capacity: "a" is oldest, never touched again
    assert cache.size == 2
    assert "a" not in cache._store
    assert "b" in cache._store
    assert "c" in cache._store
    assert cache.evictions == 1


def test_exact_lookup_refreshes_recency_and_protects_from_eviction():
    cache = Cache(max_size=2)
    cache.put("a", "1")
    cache.put("b", "2")
    cache.lookup("a")  # "a" is now MRU, "b" becomes the oldest
    cache.put("c", "3")  # should evict "b", not "a"
    assert "a" in cache._store
    assert "b" not in cache._store
    assert "c" in cache._store


def test_semantic_hit_refreshes_recency_and_protects_from_eviction():
    cache = Cache(max_size=2)
    cache.put(CAPITAL_PROMPT, "Paris")
    cache.put(UNRELATED_PROMPT, "cake")  # CAPITAL_PROMPT is now the oldest

    result = cache.lookup(CAPITAL_PARAPHRASE)  # semantic hit on CAPITAL_PROMPT's entry
    assert result.hit is True
    assert result.match_type == "semantic"

    cache.put("a new unrelated prompt", "response")  # over capacity now
    assert CAPITAL_PROMPT in cache._store  # protected: refreshed by the semantic hit
    assert UNRELATED_PROMPT not in cache._store  # evicted: was the true oldest


def test_overwrite_does_not_evict_or_grow_or_count_as_eviction():
    cache = Cache(max_size=2)
    cache.put("a", "1")
    cache.put("b", "2")
    cache.put("a", "updated")  # overwrite, not a new key
    assert cache.size == 2
    assert cache.lookup("a").response == "updated"
    assert "b" in cache._store
    assert cache.evictions == 0


def test_evictions_counter_increments_once_per_eviction():
    cache = Cache(max_size=1)
    cache.put("a", "1")
    cache.put("b", "2")  # evicts "a"
    cache.put("c", "3")  # evicts "b"
    assert cache.evictions == 2
    assert cache.size == 1


# Latency is asserted on counts and bucket routing only — never on wall-clock
# thresholds, which would fail on a loaded machine for reasons unrelated to
# the code under test.


def test_exact_hit_records_latency_in_exact_bucket():
    cache = Cache()
    cache.put("hello", "world")
    cache.lookup("hello")
    assert cache.latency["exact"].count == 1
    assert cache.latency["semantic"].count == 0
    assert cache.latency["miss"].count == 0


def test_semantic_hit_records_latency_in_semantic_bucket():
    cache = Cache()
    cache.put(CAPITAL_PROMPT, "Paris")
    cache.lookup(CAPITAL_PARAPHRASE)
    assert cache.latency["semantic"].count == 1
    assert cache.latency["exact"].count == 0
    assert cache.latency["miss"].count == 0


def test_miss_records_latency_in_miss_bucket():
    cache = Cache()
    cache.put(CAPITAL_PROMPT, "Paris")
    cache.lookup(UNRELATED_PROMPT)
    assert cache.latency["miss"].count == 1
    assert cache.latency["exact"].count == 0
    assert cache.latency["semantic"].count == 0


def test_miss_on_empty_cache_still_records_latency():
    cache = Cache()
    cache.lookup("nope")
    assert cache.latency["miss"].count == 1


def test_mean_ms_is_none_for_a_bucket_with_no_lookups():
    cache = Cache()
    assert cache.latency["exact"].mean_ms is None
    assert cache.overall_latency.mean_ms is None


def test_mean_ms_is_positive_once_a_lookup_is_recorded():
    cache = Cache()
    cache.put("hello", "world")
    cache.lookup("hello")
    assert cache.latency["exact"].mean_ms > 0


def test_overall_latency_counts_every_bucket():
    cache = Cache()
    cache.put(CAPITAL_PROMPT, "Paris")
    cache.lookup(CAPITAL_PROMPT)  # exact
    cache.lookup(CAPITAL_PARAPHRASE)  # semantic
    cache.lookup(UNRELATED_PROMPT)  # miss
    assert cache.overall_latency.count == 3
    assert all(cache.latency[bucket].count == 1 for bucket in cache.latency)


def test_timing_wrapper_does_not_change_lookup_result():
    cache = Cache()
    cache.put("hello", "world")
    result = cache.lookup("hello")
    assert result.hit is True
    assert result.response == "world"
    assert result.match_type == "exact"
    assert result.similarity == 1.0
