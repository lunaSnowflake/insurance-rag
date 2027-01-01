#!/usr/bin/env python3
"""Reranker comparison on a SAVED candidate pool: re-score the pool of every dev answerable question with another reranker and compare full@k / any@5 with the current order. Retrieval is not re-run.

    python src/rag/rerank_bakeoff.py --trace data/eval/contexts/dev_v6_trace_p100_d100.jsonl --chunks data/processed/*.chunks.jsonl --golden data/eval/golden_set.jsonl \
        --provider voyage --model rerank-2.5 --dry-run                     # counts tokens and prints the estimated cost; no call is made
    python src/rag/rerank_bakeoff.py ... --provider voyage --model rerank-2.5 --out data/eval/contexts/rerank_voyage_2.5.jsonl      # resumable

The trace's `pool` lists the candidate ids in the CURRENT reranker's order (this is the baseline). Text sent = the chunk's embed_text (same field the baseline reranker sees).
Questions: dev, gold chunks present, type not "partial" (the 251 used everywhere). Reports full@k (ALL gold chunks in the first k), any@5, MRR of the first gold chunk, and the paired count of
questions gained / lost on full@10. Keys: VOYAGE_API_KEY or COHERE_API_KEY from the environment (.env); only the last 5 characters are printed. --provider cohere uses one call per question (free trial key: about 10 rerank calls a minute, 1,000 calls a month). One key, no rotation. The test split is refused without --allow-test.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
try:
    from _progress import progress  # noqa: E402
except Exception:  # pragma: no cover
    def progress(it, **kw):
        return it

VOYAGE_URL = "https://api.voyageai.com/v1/rerank"
COHERE_URL = "https://api.cohere.com/v2/rerank"
DEFAULT_MODEL = {"voyage": "rerank-2.5", "cohere": "rerank-v3.5", "hash": "hash"}
DEFAULT_SLEEP = {"voyage": 0.0, "cohere": 6.5, "hash": 0.0}      # Cohere trial keys allow about 10 rerank calls a minute
PRICE = {"rerank-2.5": 0.05, "rerank-2.5-lite": 0.02}     # USD per 1M tokens, as listed on the providers' pages
KS = (5, 7, 10, 20)


def words(s):
    return set(w for w in "".join(c.lower() if c.isalnum() else " " for c in s).split() if len(w) > 2)


def score_hash(query, docs):
    """Test double: share of the question's words found in the clause."""
    q = words(query)
    return [len(q & words(d)) / max(1, len(q)) for d in docs], 0


def score_voyage(query, docs, model, key, timeout=180, tries=6):
    body = json.dumps({"query": query, "documents": docs, "model": model, "truncation": True}).encode()
    req = urllib.request.Request(VOYAGE_URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            sc = [0.0] * len(docs)
            for it in d["data"]:
                sc[it["index"]] = float(it["relevance_score"])
            return sc, int((d.get("usage") or {}).get("total_tokens", 0))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and t < tries - 1:
                time.sleep(min(60, 2 ** (t + 1)))
                continue
            raise SystemExit(f"Voyage HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}")
        except (urllib.error.URLError, socket.timeout, ConnectionError):
            if t < tries - 1:
                time.sleep(min(60, 2 ** (t + 1)))
                continue
            raise SystemExit("Voyage: network error after retries; run again to resume")
    raise SystemExit("unreachable")


def score_cohere(query, docs, model, key, timeout=180, tries=4):
    """One call per question (all candidates at once). Returns (scores in the order of docs, billed search units)."""
    body = json.dumps({"model": model, "query": query, "documents": docs, "top_n": len(docs)}).encode()
    req = urllib.request.Request(COHERE_URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            sc = [0.0] * len(docs)
            for it in d["results"]:
                sc[it["index"]] = float(it["relevance_score"])
            return sc, int(((d.get("meta") or {}).get("billed_units") or {}).get("search_units", 0))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and t < tries - 1:
                time.sleep(15 * (t + 1))
                continue
            raise SystemExit(f"Cohere HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}")
        except (urllib.error.URLError, socket.timeout, ConnectionError):
            if t < tries - 1:
                time.sleep(15 * (t + 1))
                continue
            raise SystemExit("Cohere: network error after retries; run again to resume")
    raise SystemExit("unreachable")


def load_jsonl(path):
    meta, rows = {}, {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except ValueError:
            break                                   # a half-written last line
        if "_meta" in d:
            meta = d["_meta"]
        elif "id" in d:
            rows[d["id"]] = d
    return meta, rows


def load_texts(paths):
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["chunk_id"]] = r.get("embed_text") or r["text"]
    return out


def metrics(orders, gold):
    """orders {qid: [ids best first]}, gold {qid: set}. Returns {name: value} over the questions in both."""
    qs = [q for q in orders if q in gold]
    n = len(qs)
    out = {"n": n}
    for k in KS:
        out[f"full@{k}"] = sum(gold[q] <= set(orders[q][:k]) for q in qs) / n
    out["any@5"] = sum(bool(gold[q] & set(orders[q][:5])) for q in qs) / n
    rr = 0.0
    for q in qs:
        r = next((i for i, c in enumerate(orders[q], 1) if c in gold[q]), None)
        rr += 1 / r if r else 0
    out["mrr"] = rr / n
    return out


def paired(old, new, gold, k=10):
    qs = [q for q in old if q in new and q in gold]
    was = {q: gold[q] <= set(old[q][:k]) for q in qs}
    now = {q: gold[q] <= set(new[q][:k]) for q in qs}
    return sum(now[q] and not was[q] for q in qs), sum(was[q] and not now[q] for q in qs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--chunks", nargs="+", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--provider", default="voyage", choices=["voyage", "cohere", "hash"])
    ap.add_argument("--model", default=None, help="default: rerank-2.5 (voyage), rerank-v3.5 (cohere)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sleep", type=float, default=None, help="seconds to wait between calls (default 6.5 for cohere trial keys, else 0)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a smoke test)")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("refusing the test split without --allow-test")
    a.model = a.model or DEFAULT_MODEL[a.provider]
    if a.sleep is None:
        a.sleep = DEFAULT_SLEEP[a.provider]
    for p in [a.trace, a.golden, *a.chunks]:
        if not Path(p).exists():
            raise SystemExit(f"file not found: {p}")
    gq = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    gq = [q for q in gq if q["split"] == a.split and q.get("gold_chunks") and q.get("type") != "partial"]
    _, trace = load_jsonl(a.trace)
    texts = load_texts(a.chunks)
    gq = [q for q in gq if q["id"] in trace][:a.limit]
    gold = {q["id"]: set(q["gold_chunks"]) for q in gq}
    old = {q["id"]: list(trace[q["id"]]["pool"]) for q in gq}
    miss = {c for o in old.values() for c in o if c not in texts}
    if miss:
        raise SystemExit(f"{len(miss)} pool ids are not in the chunk files (e.g. {sorted(miss)[:3]})")
    pool_n = sorted({len(o) for o in old.values()})
    chars = sum(len(q["question"]) * len(old[q["id"]]) + sum(len(texts[c]) for c in old[q["id"]]) for q in gq)
    est = chars / 4
    price = PRICE.get(a.model)
    print(f"{len(gq)} {a.split} answerable questions, pool sizes {pool_n}; about {est / 1e6:.1f}M tokens if the query is counted once per clause (chars/4)"
          + (f", about ${est / 1e6 * price:.2f} at ${price}/M" if price else ""))
    if a.provider == "cohere":
        print(f"cohere: one call per question = {len(gq)} calls (a trial key allows about 1,000 calls a month in total and 10 rerank calls a minute, so about {len(gq) * max(a.sleep, 6.0) / 60:.0f} minutes)")
    if a.dry_run:
        return
    key = None
    if a.provider == "voyage":
        key = os.environ.get("VOYAGE_API_KEY")
        if not key:
            raise SystemExit("VOYAGE_API_KEY is not set (put it in .env and load it; never paste it into a file)")
        print(f"key ...{key[-5:]}  model {a.model}")
    if a.provider == "cohere":
        key = os.environ.get("COHERE_API_KEY")
        if not key:
            raise SystemExit("COHERE_API_KEY is not set (put it in .env and load it; never paste it into a file)")
        print(f"key ...{key[-5:]}  model {a.model}")
    meta = {"provider": a.provider, "model": a.model, "trace": a.trace.name, "split": a.split, "text_field": "embed_text"}
    new, tokens = {}, 0
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists() and a.out.stat().st_size:
            m, prev = load_jsonl(a.out)
            if m != meta:
                raise SystemExit(f"{a.out} was made with {m}, not {meta}; use another --out or delete it")
            new = {i: r["ranked"] for i, r in prev.items()}
            tokens = sum(r.get("tokens", 0) for r in prev.values())
            good = [json.dumps({"_meta": m})] + [json.dumps(r) for r in prev.values()]
            a.out.write_text("\n".join(good) + "\n", encoding="utf-8")        # drops a half-written last line
            print(f"resume: {len(new)} questions already done")
        else:
            a.out.write_text(json.dumps({"_meta": meta}) + "\n", encoding="utf-8")
    todo = [q for q in gq if q["id"] not in new]
    fh = open(a.out, "a", encoding="utf-8") if a.out else None
    for q in progress(todo, desc=f"rerank {a.model}", unit="q"):
        ids = old[q["id"]]
        docs = [texts[c] for c in ids]
        if a.provider == "voyage":
            sc, tk = score_voyage(q["question"], docs, a.model, key)
        elif a.provider == "cohere":
            sc, tk = score_cohere(q["question"], docs, a.model, key)
        else:
            sc, tk = score_hash(q["question"], docs)
        order = sorted(range(len(ids)), key=lambda i: -sc[i])
        new[q["id"]] = [ids[i] for i in order]
        tokens += tk
        if fh:
            fh.write(json.dumps({"id": q["id"], "ranked": new[q["id"]], "scores": [round(sc[i], 4) for i in order], "tokens": tk}) + "\n")
            fh.flush()
        if a.sleep:
            time.sleep(a.sleep)
    if fh:
        fh.close()
    mo, mn = metrics(old, gold), metrics({q: new[q] for q in gold if q in new}, gold)
    print(f"\n{'search units billed' if a.provider == 'cohere' else 'tokens used'}: {tokens}" + (f"  (about ${tokens / 1e6 * price:.3f})" if price and a.provider == "voyage" else ""))
    print(f"\n{'':>22}" + "".join(f"{k:>9}" for k in [f'full@{k}' for k in KS] + ['any@5', 'mrr']))
    for name, m in (("current reranker", mo), (f"{a.model}", mn)):
        print(f"{name:>22}" + "".join(f"{m[k]:9.3f}" for k in [f'full@{k}' for k in KS] + ['any@5', 'mrr']) + f"   (n={m['n']})")
    g, l = paired(old, new, gold)
    print(f"\nfull@10 paired: gained {g}, lost {l}  (rule: gained at least twice lost)")
    d10, da5 = mn["full@10"] - mo["full@10"], mn["any@5"] - mo["any@5"]
    ok = d10 >= 0.05 - 1e-9 and da5 >= -0.01 - 1e-9 and g >= 2 * l
    print(f"rules: full@10 change {d10:+.3f} (need +0.050), any@5 change {da5:+.3f} (need >= -0.010), paired gained>=2x lost: {g >= 2 * l}  ->  "
          f"{'CANDIDATE' if ok else 'not a candidate'}")


if __name__ == "__main__":
    main()