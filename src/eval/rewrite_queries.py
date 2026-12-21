#!/usr/bin/env python3
"""Rewrite customer questions (English / Hinglish, typos, slang) into one plain English question, once, and save them.

    export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY=...
    python src/eval/rewrite_queries.py --golden data/eval/golden_set.jsonl --split dev \
        --provider gemini --model <model id> --out data/eval/rewrites/dev_gemini_v1.jsonl

Why a separate step: the rewrite is an LLM call, so it is slow, costs money or quota, and is not reproducible unless saved.
Running it once and saving the result means retrieval_eval.py can test it as many times as needed with identical input,
and latency is recorded per question (the harness adds it to ms/q).

Fairness rules built in:
  * The rewriter sees ONLY the question text. Never gold chunks, answers, split labels or retrieval results.
  * The prompt below is fixed and versioned (PROMPT_ID is a hash of it). It contains no question from the golden set and
    was written before any rewrite result was seen. If it is edited, that is a new version and a new ablation row, and
    the dev set has then been used to choose the prompt, which must be said when reporting the number.
  * temperature 0; the provider, model id and PROMPT_ID are stored in the first line of the output file.
  * `--split test` is refused unless --allow-test is given (the test split stays untouched until the final run).
  * It resumes: questions already in the output file are skipped; a different model or prompt is refused.
Only the standard library is used (urllib). Provider code was tested with recorded-shape responses, not against the live
APIs from the build environment; check the first few rewrites by eye (--limit 3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from _env import load_env
from _progress import progress, write

PROMPT = """You help a search engine find clauses in English health-insurance policy documents.
The customer's question may be in English, in Hindi written in Roman letters (Hinglish), or a mix, and may contain
spelling mistakes, slang, abbreviations and extra punctuation.

Rewrite the question as ONE clear, complete question in plain English.

Rules:
- Keep the meaning exactly. Do not answer the question. Do not add facts, assumptions or policy terms the customer did not say.
- Translate Hindi words into their plain English meaning (for example "dawai" = medicine, "ghar" = home, "saal" = year).
- Fix spelling mistakes and expand abbreviations and slang.
- Keep every number, amount, percentage, duration, and every insurer, plan or add-on name exactly as written.
- Drop filler, greetings and repeated punctuation.
- Output only the rewritten question, on one line, with no quotes or explanation.

Question: {question}
Rewritten question:"""
PROMPT_ID = hashlib.sha1(PROMPT.encode()).hexdigest()[:8]
TEMPERATURE = 0.0
MAX_TOKENS = 1024   # generous: some models count hidden 'thinking' tokens against this limit


def build_prompt(question):
    return PROMPT.format(question=question.strip())


def clean(text):
    """Model output -> one line. Fails loudly instead of silently returning the original question."""
    if not isinstance(text, str):
        raise ValueError("model returned no text")
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        raise ValueError("model returned empty text")
    s = lines[0]
    low = s.lower()
    for pre in ("rewritten question:", "rewritten:", "question:"):
        if low.startswith(pre):
            s = s[len(pre):].strip()
            break
    s = s.strip().strip('"').strip("'").strip()
    if not s:
        raise ValueError("model returned an empty rewrite")
    if len(s) > 600:
        raise ValueError("rewrite longer than 600 characters; not a rewrite")
    return s


# ---------------------------------------------------------------- providers
def parse_gemini(resp):
    try:
        return resp["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        reason = (resp.get("promptFeedback") or {}).get("blockReason") if isinstance(resp, dict) else None
        raise ValueError(f"unexpected Gemini response (blocked: {reason})" if reason else "unexpected Gemini response shape")


def parse_anthropic(resp):
    try:
        return "".join(b["text"] for b in resp["content"] if b.get("type") == "text")
    except (KeyError, TypeError):
        raise ValueError("unexpected Anthropic response shape")


def _retry_after(err, now=time.time):
    """Seconds the server asks us to wait: the Retry-After header (capped at 120), else OpenRouter's X-RateLimit-Reset
    (epoch milliseconds) when that is within 2 minutes; None otherwise (a reset hours away is a daily quota: do not wait)."""
    try:
        return min(120.0, max(0.0, float(err.headers.get("Retry-After"))))
    except (TypeError, ValueError, AttributeError):
        pass
    try:
        wait = float(err.headers.get("X-RateLimit-Reset")) / 1000.0 - now()
        return wait + 1.0 if 0 <= wait <= 120 else None
    except (TypeError, ValueError, AttributeError):
        return None


KEY_TAG = {"tail": ""}     # set by callers so the "provider busy" lines say which key was used (last 5 characters only)


def post_json(url, headers, body, retries=5, sleep=time.sleep, opener=urllib.request.urlopen):
    """POST JSON. On rate limits / overload (429, 5xx) wait and retry: the server's Retry-After if it sends one, otherwise
    3, 6, 12, 24 s. Anything else, or running out of attempts, raises."""
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with opener(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = _retry_after(e)
                wait = min(60, 2 ** attempt * 3) if wait is None else wait
                write(f"  provider busy (HTTP {e.code}{', key ' + KEY_TAG['tail'] if KEY_TAG['tail'] else ''}); waiting {wait:.0f}s, retry {attempt + 2}/{retries}")
                sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} from provider: {e.read().decode(errors='replace')[:300]}")
        except urllib.error.URLError as e:
            if attempt < retries - 1:
                sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"network error: {e.reason}")


def call_gemini(model, key, prompt, **kw):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": MAX_TOKENS}}
    return parse_gemini(post_json(url, {"x-goog-api-key": key}, body, **kw))


def call_anthropic(model, key, prompt, **kw):
    body = {"model": model, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
            "messages": [{"role": "user", "content": prompt}]}
    return parse_anthropic(post_json("https://api.anthropic.com/v1/messages",
                                     {"x-api-key": key, "anthropic-version": "2023-06-01"}, body, **kw))


def call_echo(model, key, prompt, **kw):
    """Offline stand-in for tests of the plumbing. Returns the question unchanged: it measures nothing about rewriting."""
    return prompt.rsplit("Question:", 1)[1].split("Rewritten question:")[0].strip()


PROVIDERS = {"gemini": (call_gemini, "GEMINI_API_KEY"),
             "anthropic": (call_anthropic, "ANTHROPIC_API_KEY"),
             "echo": (call_echo, None)}


# ---------------------------------------------------------------- file format
def load_rewrites(path):
    """Return (meta, {question: (rewrite, ms)}). First line is {"_meta": {...}}."""
    meta, out = {}, {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if "_meta" in r:
            meta = r["_meta"]
        else:
            out[r["question"]] = (r["rewrite"], float(r.get("ms", 0.0)))
    return meta, out


def rewritten_query(question, rewrite, mode):
    """replace: search with the rewrite only. append: original words first, then the rewrite."""
    if mode == "replace":
        return rewrite
    if mode == "append":
        return f"{question} {rewrite}"
    raise ValueError(f"unknown rewrite mode {mode!r}")


def main(argv=None, sleep=time.sleep):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--allow-test", action="store_true", help="needed for --split test/all (final run only)")
    ap.add_argument("--verified-only", action="store_true")
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--model", default="", help="exact model id; required for gemini/anthropic, no default on purpose")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (for a trial)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between calls (free tiers have rate limits)")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt for the first question and stop")
    a = ap.parse_args(argv)
    load_env()

    if a.split in ("test", "all") and not a.allow_test:
        raise SystemExit("refusing to touch the test split: it stays untouched until the final run (use --allow-test then)")
    if a.provider != "echo" and not a.model:
        raise SystemExit("--model is required (exact id; pinned model names are part of the result)")

    qs = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    if a.split != "all":
        qs = [q for q in qs if q["split"] == a.split]
    if a.verified_only:
        qs = [q for q in qs if q.get("verified_by_human")]
    if a.limit:
        qs = qs[:a.limit]
    if a.dry_run:
        print(build_prompt(qs[0]["question"]))
        return 0

    fn, env = PROVIDERS[a.provider]
    key = os.environ.get(env, "") if env else ""
    if env and not key:
        raise SystemExit(f"set {env} in the environment first")
    meta = {"provider": a.provider, "model": a.model or "none", "prompt_id": PROMPT_ID, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            "split": a.split, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    done = {}
    if a.out.exists():
        old_meta, done = load_rewrites(a.out)
        same = all(old_meta.get(k) == meta[k] for k in ("provider", "model", "prompt_id", "temperature"))
        if not same:
            raise SystemExit(f"{a.out} was made with {old_meta}; refusing to mix with a different model or prompt. Use a new --out.")
    else:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(json.dumps({"_meta": meta}) + "\n")

    todo = [q for q in qs if q["question"] not in done]
    print(f"{len(qs)} questions, {len(done)} already done, {len(todo)} to rewrite with {a.provider} {a.model} (prompt {PROMPT_ID})")
    with open(a.out, "a", encoding="utf-8") as f:
        for i, q in enumerate(progress(todo, desc="rewriting", total=len(todo), unit="q"), 1):
            t0 = time.perf_counter()
            try:
                rw = clean(fn(a.model, key, build_prompt(q["question"]), sleep=sleep))
            except (RuntimeError, ValueError) as e:
                raise SystemExit(f"stopped at question {i} of {len(todo)}: {e}\n"
                                 f"{i - 1} rewrites from this run are saved in {a.out}; run the same command again to resume.")
            ms = (time.perf_counter() - t0) * 1000
            f.write(json.dumps({"question": q["question"], "rewrite": rw, "ms": round(ms, 1)}, ensure_ascii=False) + "\n")
            f.flush()
            if i <= 3 or i % 20 == 0:
                write(f"  [{i}/{len(todo)}] {q['question'][:70]!r}\n        -> {rw[:90]!r}")
            sleep(a.pause)
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())