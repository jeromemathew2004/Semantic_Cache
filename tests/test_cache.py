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
