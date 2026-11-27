"""
test_cache.py: Unit tests for TTLCache, SQLiteLLMCache, and LLM cache configuration.
"""

import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.caches import BaseCache, InMemoryCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.outputs import Generation

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.cache import (
    SQLiteLLMCache,
    TTLCache,
    clear_llm_cache,
    configure_llm_cache,
)


def test_ttl_cache_hit_miss_and_lru_eviction() -> None:
    """Test TTLCache stores entries, tracks hits/misses, and evicts least-recently-used keys."""
    cache: TTLCache[str] = TTLCache(max_entries=2, ttl_seconds=60.0, enabled=True)

    assert cache.get("missing") is None
    cache.set("k1", "v1")
    cache.set("k2", "v2")
    assert cache.get("k1") == "v1"  # Promotes k1 to MRU; k2 becomes LRU

    cache.set("k3", "v3")  # Should evict k2
    assert cache.get("k2") is None
    assert cache.get("k1") == "v1"
    assert cache.get("k3") == "v3"

    stats: dict[str, Any] = cache.stats()
    assert stats.get("size") == 2
    assert stats.get("hits") == 3
    assert stats.get("misses") == 2


def test_ttl_cache_expiration() -> None:
    """Test TTLCache expires entries after ttl_seconds elapses."""
    cache: TTLCache[str] = TTLCache(max_entries=10, ttl_seconds=0.05, enabled=True)
    cache.set("ephemeral", "payload")
    assert cache.get("ephemeral") == "payload"

    time.sleep(0.08)
    assert cache.get("ephemeral") is None


def test_ttl_cache_disabled_and_clear() -> None:
    """Test disabled TTLCache is a no-op and clear removes all entries."""
    disabled_cache: TTLCache[str] = TTLCache(max_entries=10, ttl_seconds=60.0, enabled=False)
    disabled_cache.set("k1", "v1")
    assert disabled_cache.get("k1") is None

    active_cache: TTLCache[str] = TTLCache(max_entries=10, ttl_seconds=60.0, enabled=True)
    active_cache.set("a", "1")
    active_cache.set("b", "2")
    assert active_cache.clear() == 2
    assert active_cache.get("a") is None


def test_sqlite_llm_cache_roundtrip(tmp_path: Path) -> None:
    """Test SQLiteLLMCache persists, looks up, and clears Generation objects."""
    db_path: Path = tmp_path / "llm_cache.db"
    cache = SQLiteLLMCache(database_path=db_path)

    generations = [Generation(text="Cached Gemini answer")]
    assert cache.lookup("prompt-1", "gemini-model") is None

    cache.update("prompt-1", "gemini-model", generations)
    loaded = cache.lookup("prompt-1", "gemini-model")
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded[0].text == "Cached Gemini answer"

    cache.clear()
    assert cache.lookup("prompt-1", "gemini-model") is None


def test_configure_llm_cache_backends(tmp_path: Path) -> None:
    """Test configure_llm_cache supports memory, sqlite, and disabled configurations."""
    previous_cache: BaseCache | None = get_llm_cache()
    try:
        mem_cache = configure_llm_cache(
            {
                "caching": {
                    "enabled": True,
                    "llm_cache_enabled": True,
                    "llm_cache_backend": "memory",
                    "llm_cache_maxsize": 64,
                }
            }
        )
        assert isinstance(mem_cache, InMemoryCache)
        assert get_llm_cache() is mem_cache

        db_file: Path = tmp_path / "test_llm.db"
        sql_cache = configure_llm_cache(
            {
                "caching": {
                    "enabled": True,
                    "llm_cache_enabled": True,
                    "llm_cache_backend": "sqlite",
                    "llm_cache_sqlite_path": str(db_file),
                }
            }
        )
        assert isinstance(sql_cache, SQLiteLLMCache)
        assert clear_llm_cache() is True

        disabled = configure_llm_cache({"caching": {"enabled": False}})
        assert disabled is None
        assert get_llm_cache() is None
        assert clear_llm_cache() is False
    finally:
        set_llm_cache(previous_cache)
