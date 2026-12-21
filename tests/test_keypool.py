import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import pytest
from _env import KeyPool, call_with_pool, tail


def test_tail_shows_only_last_five():
    assert tail("AIzaSyABCDEFGHIJ12345") == "…12345"
    assert "AIza" not in tail("AIzaSyABCDEFGHIJ12345")


def test_pool_reads_both_names_and_skips_duplicates():
    p = KeyPool("GEMINI_API_KEY", {"GEMINI_API_KEY": "aaaaa11111", "GEMINI_API_KEY2": "bbbbb22222"})
    assert len(p) == 2 and p.tail == "…11111"
    assert KeyPool("K", {"K": "same00000", "K2": "same00000"}).keys == ["same00000"]
    d = p.describe()
    assert "…11111" in d and "…22222" in d and "aaaaa1" not in d


def test_switches_key_on_429_and_counts():
    p = KeyPool("K", {"K": "aaaaa11111", "K2": "bbbbb22222"})
    seen, said = [], []

    def fn(model, key, prompt, **kw):
        seen.append(key)
        if key == "aaaaa11111":
            raise RuntimeError("HTTP 429 from provider: quota")
        return "ok"
    assert call_with_pool(p, fn, "m", "x", announce=said.append) == "ok"
    assert seen == ["aaaaa11111", "bbbbb22222"] and p.tail == "…22222" and p.used == {"…22222": 1}
    assert "…11111" in said[0] and "…22222" in said[0]


def test_all_keys_limited_raises_and_other_errors_pass_through():
    p = KeyPool("K", {"K": "aaaaa11111", "K2": "bbbbb22222"})

    def limited(model, key, prompt, **kw):
        raise RuntimeError("HTTP 429 x")
    with pytest.raises(RuntimeError, match="every key is rate-limited"):
        call_with_pool(p, limited, "m", "x", announce=lambda s: None, wait=lambda s: None)

    def bad(model, key, prompt, **kw):
        raise RuntimeError("HTTP 400 bad")
    with pytest.raises(RuntimeError, match="HTTP 400"):
        call_with_pool(p, bad, "m", "x", announce=lambda s: None)


def test_single_key_keeps_normal_retry_behaviour():
    p = KeyPool("K", {"K": "aaaaa11111"})
    got = {}

    def fn(model, key, prompt, **kw):
        got.update(kw)
        return "ok"
    call_with_pool(p, fn, "m", "x", announce=print, max_tokens=5)
    assert "retries" not in got and got["max_tokens"] == 5


def test_waits_and_goes_round_again_when_every_key_is_limited_for_a_minute():
    p = KeyPool("K", {"K": "aaaaa11111", "K2": "bbbbb22222"})
    calls, waits = [], []

    def fn(model, key, prompt, **kw):
        calls.append(key)
        if len(calls) <= 2:                 # both keys limited once (a per-minute limit), then fine
            raise RuntimeError("HTTP 429 x")
        return "ok"
    assert call_with_pool(p, fn, "m", "x", announce=lambda s: None, wait=waits.append, cooldown=60) == "ok"
    assert waits == [60] and len(calls) == 3


def test_single_key_waits_too():
    p = KeyPool("K", {"K": "aaaaa11111"})
    n = []

    def fn(model, key, prompt, **kw):
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("HTTP 429 x")
        return "ok"
    waits = []
    assert call_with_pool(p, fn, "m", "x", announce=lambda s: None, wait=waits.append) == "ok" and waits == [60]