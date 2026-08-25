from app.cache import Cache


def test_put_then_get_returns_stored_response():
    cache = Cache()
    cache.put("hello", "world")
    assert cache.get("hello") == "world"


def test_get_unknown_prompt_returns_none_and_counts_miss():
    cache = Cache()
    assert cache.get("nope") is None
    assert cache.misses == 1
    assert cache.hits == 0


def test_get_known_prompt_counts_hit():
    cache = Cache()
    cache.put("hello", "world")
    cache.get("hello")
    assert cache.hits == 1
    assert cache.misses == 0


def test_put_overwrites_existing_key():
    cache = Cache()
    cache.put("hello", "world")
    cache.put("hello", "updated")
    assert cache.get("hello") == "updated"


def test_hit_rate_is_zero_with_no_lookups():
    cache = Cache()
    assert cache.hit_rate == 0.0


def test_hit_rate_reflects_mixed_hits_and_misses():
    cache = Cache()
    cache.put("a", "1")
    cache.get("a")  # hit
    cache.get("a")  # hit
    cache.get("b")  # miss
    assert cache.hit_rate == 2 / 3


def test_size_reflects_distinct_prompts():
    cache = Cache()
    cache.put("a", "1")
    cache.put("b", "2")
    cache.put("a", "3")  # overwrite, not a new entry
    assert cache.size == 2
