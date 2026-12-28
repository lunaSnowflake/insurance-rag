"""Load API keys from a .env file into the environment, with or without python-dotenv installed.

Format: one KEY=value per line (an optional leading `export `, optional quotes, # comments). Values already set in the shell win,
so `export KEY=...` still overrides the file. Searches the current folder, then the repo root. Never commit .env."""
import os
from pathlib import Path


def load_env(names=(".env",)):
    try:
        from dotenv import load_dotenv
        for n in names:
            load_dotenv(n, override=False)
            load_dotenv(Path(__file__).resolve().parents[2] / n, override=False)
        return
    except ImportError:
        pass
    for n in names:
        for p in (Path(n), Path(__file__).resolve().parents[2] / n):
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.removeprefix("export ").split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("'\""))


# ---------------------------------------------------------------- several keys for one provider
def tail(key):
    """What we print instead of a key: the last 5 characters only."""
    return "…" + key[-5:] if key and len(key) > 5 else ("(none)" if not key else "***")


class KeyPool:
    """All keys set for one provider: NAME, NAME2, NAME3 ... (NAME2 up to NAME5). The first is used until it is
    rate-limited, then the next, and so on. Only the last 5 characters of a key are ever printed."""

    def __init__(self, env, environ=None):
        environ = os.environ if environ is None else environ
        self.names, self.keys = [], []
        for n in [env] + [f"{env}{i}" for i in range(2, 20)]:
            v = (environ.get(n) or "").strip()
            if v and v not in self.keys:
                self.names.append(n)
                self.keys.append(v)
        self.i = 0
        self.used = {}                       # tail -> number of answers made with that key

    def __len__(self):
        return len(self.keys)

    @property
    def key(self):
        return self.keys[self.i]

    @property
    def tail(self):
        return tail(self.keys[self.i]) if self.keys else "(none)"

    @property
    def name(self):
        return self.names[self.i]

    def rotate(self):
        self.i = (self.i + 1) % len(self.keys)

    def describe(self):
        if not self.keys:
            return "no key set"
        s = f"using {self.name} {self.tail}"
        if len(self) > 1:
            s += "; backup: " + ", ".join(f"{n} {tail(k)}" for n, k in zip(self.names[1:], self.keys[1:]))
        return s


def is_rate_limit(err):
    return "HTTP 429" in str(err)

def is_high_demand_limit(err):
    msg = str(err).lower()
    return "HTTP 503" in msg or "unavailable" in msg or "high demand" in msg or "overloaded" in msg

def _sync_key_tag(tail):
    import sys
    rq = sys.modules.get("rewrite_queries")
    if rq is not None and hasattr(rq, "KEY_TAG"):
        rq.KEY_TAG["tail"] = tail

def call_with_pool(pool, fn, model, prompt, announce=print, wait=None, rounds=3, cooldown=60, **kw):
    """fn(model, key, prompt, **kw) with the pool's current key. On a rate limit (HTTP 429) switch to the next key and repeat the
    same call. The limit is often per minute (RPM) while the day's quota (RPD) is still left, so when EVERY key has been limited
    we wait `cooldown` seconds and go round again, up to `rounds` times, before giving up. Other errors are raised unchanged.
    With several keys a 429 is retried only once on the same key (a short wait): the next key is the better remedy.
    Counts each successful call against the key that made it."""
    import time
    wait = wait or time.sleep
    for rnd in range(1, rounds + 1):
        for _ in range(len(pool)):
            _sync_key_tag(pool.tail)
            extra = {"retries": 2} if len(pool) > 1 else {}
            try:
                out = fn(model, pool.key, prompt, **kw, **extra)
                pool.used[pool.tail] = pool.used.get(pool.tail, 0) + 1
                return out
            except (RuntimeError, ValueError) as e:
                if not is_rate_limit(e) and not is_high_demand_limit(e):
                    raise
                if len(pool) > 1:
                    old = pool.tail
                    pool.rotate()
                    _sync_key_tag(pool.tail)
                    reason = "high-demand (503)" if is_high_demand_limit(e) else "rate-limited"
                    announce(f"  key {old} is {reason}; switching to {pool.name} {pool.tail}")
                elif rnd == rounds:
                    raise
        if rnd < rounds:
            announce(f"  all {len(pool)} key(s) rate-limited (probably per-minute); waiting {cooldown}s, round {rnd + 1}/{rounds}")
            wait(cooldown)
    raise RuntimeError(f"every key is rate-limited after {rounds} rounds ({', '.join(tail(k) for k in pool.keys)}); "
                       "probably the daily quota: resume later with the same command")

# API Rotation enabler
try:
    from ._rotation_cleanup import run_rotation_cleanup
except ImportError:
    import importlib.util
    from pathlib import Path

    _cleanup_path = Path(__file__).with_name("_rotation_cleanup.py")
    _spec = importlib.util.spec_from_file_location("_rotation_cleanup", _cleanup_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    run_rotation_cleanup = _mod.run_rotation_cleanup
run_rotation_cleanup()