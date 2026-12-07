#!/usr/bin/env python3
"""Retrieval ablation row: same text, different chunk boundaries, scored on the golden set.

    python src/eval/retrieval_eval.py \
        --chunks data/processed/nb-reassure30-pw.chunks.jsonl data/processed/icici-chi-pw.chunks.jsonl \
        --golden data/eval/golden_set.jsonl --split dev --out results/ablation.csv

Rows produced: {clause, fixed512} x {bm25, dense, hybrid}   (choose with --retrievers bm25 dense hybrid)
  clause   - chunks exactly as the clause-aware splitter made them
  fixed512 - the SAME text concatenated per document and cut into 512-token windows, 10% overlap
  bm25     - keyword search          dense - BGE-M3 embeddings (cosine)      hybrid - BM25 + dense fused with RRF
  --embed-field embed_text adds a clause row that embeds the breadcrumb ("Doc > Section > Clause") text instead
  of the bare clause text (the contextual-chunk ablation). Needs: pip install sentence-transformers numpy

Fair comparison: both rows search the same words; only the boundaries differ. A fixed window is a hit for
a gold clause if it covers >= 50% of that clause's characters (or >= 50% of the window when the clause is
longer than the window). No-answer questions have no gold and are excluded from recall/MRR.
BM25 needs nothing installed. Dense/hybrid need numpy + sentence-transformers (embeddings are cached in .cache/).
Context cost: avg_tok@5 = average size (words+punctuation) of the top-5 chunks; a hit that costs 5 windows of 512 is
not as good as one that costs 5 short clauses, so read hit@5 next to it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE)
WORD = re.compile(r"\w+", re.UNICODE)
STOP = set("a an the of to in is are was be and or for on at by with as it its this that i my me do does can if "
           "what how which who when from under any".split())
KS = (1, 3, 5, 10)


def load_chunks(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return rows


def clause_units(rows):
    return [dict(id=r["chunk_id"], doc=r["doc_id"], text=r["text"], etext=r.get("embed_text") or r["text"],
                 spans={r["chunk_id"]: 1.0}) for r in rows]


def fixed_units(rows, size=512, overlap=0.10, hit_frac=0.5):
    """Concatenate chunk texts per doc (file order = document order), cut into token windows."""
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    units = []
    for doc, rs in by_doc.items():
        text, spans = "", []          # spans: (start, end, chunk_id) in chars
        for r in rs:
            start = len(text)
            text += r["text"] + "\n\n"
            spans.append((start, start + len(r["text"]), r["chunk_id"]))
        toks = [(m.start(), m.end()) for m in TOK.finditer(text)]
        step = max(1, int(size * (1 - overlap)))
        for k, i in enumerate(range(0, len(toks), step)):
            win = toks[i:i + size]
            a, b = win[0][0], win[-1][1]
            cover = {}
            for s, e, cid in spans:
                ov = max(0, min(b, e) - max(a, s))
                need = hit_frac * min(e - s, b - a)
                if ov >= need and ov > 0:
                    cover[cid] = 1.0
            units.append(dict(id=f"{doc}:fixed#{k}", doc=doc, text=text[a:b], etext=text[a:b], spans=cover))
            if i + size >= len(toks):
                break
    return units


def tokenize(s):
    return [w for w in WORD.findall(s.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, q):
        qs = tokenize(q)
        out = []
        for t, L in zip(self.tf, self.len):
            s = 0.0
            for w in qs:
                f = t.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


class Retriever:
    def __init__(self, units):
        self.units = units

    def rank(self, q, k):
        raise NotImplementedError


class BM25Retriever(Retriever):
    def __init__(self, units):
        super().__init__(units)
        self.bm = BM25([u["text"] for u in units])

    def rank(self, q, k):
        sc = self.bm.scores(q)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [self.units[i] for i in order]


class Embedder:
    """BGE-M3 via sentence-transformers (MPS on Apple silicon, CUDA, else CPU). Embeddings cached on disk."""
    name = "BAAI/bge-m3"

    def __init__(self, cache_dir=Path(".cache/embeddings")):
        self.cache_dir = cache_dir
        self.model = None

    def _load(self):
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"loading {self.name} on {dev} ...")
        self.model = SentenceTransformer(self.name, device=dev)
        self.model.max_seq_length = 1024

    def encode(self, texts, batch_size=16):
        import numpy as np
        key = hashlib.sha1((self.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
        f = self.cache_dir / f"{key}.npy"
        if f.exists():
            return np.load(f)
        if self.model is None:
            self._load()
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 40)
        v = np.asarray(v, dtype="float32")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(f, v)
        return v


class HashEmbedder:
    """Test double: bag-of-words hashed into 256 dims. Lets the plumbing be tested without downloading a model."""
    name = "hash"

    def encode(self, texts, batch_size=16):
        import numpy as np
        v = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in tokenize(t):
                v[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-9)


class DenseRetriever(Retriever):
    def __init__(self, units, embedder, field="text"):
        super().__init__(units)
        self.emb = embedder
        self.mat = embedder.encode([u[field] for u in units])

    def rank(self, q, k):
        sims = self.mat @ self.emb.encode([q])[0]
        order = sims.argsort()[::-1][:k]
        return [self.units[i] for i in order]


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (k0 + rank). k0 = 60 is the usual default."""

    def __init__(self, units, parts, k0=60, depth=50):
        super().__init__(units)
        self.parts, self.k0, self.depth = parts, k0, depth

    def rank(self, q, k):
        score, by_id = {}, {}
        for p in self.parts:
            for r, u in enumerate(p.rank(q, self.depth), 1):
                score[u["id"]] = score.get(u["id"], 0.0) + 1.0 / (self.k0 + r)
                by_id[u["id"]] = u
        return [by_id[i] for i in sorted(score, key=lambda i: -score[i])[:k]]


def score_question(ranked, gold):
    """Return (hit-any@k dict, gold-recall@k dict, reciprocal rank). A unit covers gold ids via unit['spans']."""
    first = None
    hit = {k: 0.0 for k in KS}
    rec = {k: 0.0 for k in KS}
    for k in KS:
        covered = set()
        for u in ranked[:k]:
            covered |= {g for g in gold if g in u["spans"]}
        hit[k] = 1.0 if covered else 0.0
        rec[k] = len(covered) / len(gold)
    for r, u in enumerate(ranked, 1):
        if any(g in u["spans"] for g in gold):
            first = r
            break
    return hit, rec, (1.0 / first if first else 0.0)


def evaluate(retr, questions):
    per = []
    for q in questions:
        gold = q["gold_chunks"]
        if not gold:
            continue
        ranked = retr.rank(q["question"], max(KS))
        hit, rec, rr = score_question(ranked, gold)
        cost = sum(len(TOK.findall(u["text"])) for u in ranked[:5]) / max(1, len(ranked[:5]))
        per.append(dict(id=q["id"], type=q["type"], language=q["language"], hit=hit, rec=rec, rr=rr, cost=cost,
                        top1=ranked[0]["id"] if ranked else ""))
    return per


def summarise(per, label):
    def agg(rows):
        n = len(rows)
        if not n:
            return None
        d = {f"hit@{k}": sum(r["hit"][k] for r in rows) / n for k in KS}
        d["recall@5"] = sum(r["rec"][5] for r in rows) / n
        d["mrr"] = sum(r["rr"] for r in rows) / n
        d["avg_tok@5"] = sum(r["cost"] for r in rows) / n
        d["n"] = n
        return d
    out = [(label, "all", agg(per))]
    for key in ("type", "language"):
        for v in sorted({r[key] for r in per}):
            out.append((label, f"{key}={v}", agg([r for r in per if r[key] == v])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", nargs="+", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--overlap", type=float, default=0.10)
    ap.add_argument("--retrievers", nargs="+", default=["bm25"], choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--embedder", default="bge-m3", choices=["bge-m3", "hash"])
    ap.add_argument("--embed-field", default="text", choices=["text", "embed_text"],
                    help="what the clause row embeds; embed_text = breadcrumb/contextual version")
    ap.add_argument("--verified-only", action="store_true", help="skip rows with verified_by_human false")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--misses", type=Path, help="write per-question misses (hit@5 = 0) of every row here")
    a = ap.parse_args(argv)

    rows = load_chunks(a.chunks)
    qs = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    if a.split != "all":
        qs = [q for q in qs if q["split"] == a.split]
    if a.verified_only:
        qs = [q for q in qs if q.get("verified_by_human")]
    known = {r["chunk_id"] for r in rows}
    bad = [g for q in qs for g in q["gold_chunks"] if g not in known]
    if bad:
        raise SystemExit(f"gold ids not in chunk files: {bad}")

    emb = HashEmbedder() if a.embedder == "hash" else Embedder()
    sets = [("clause", clause_units(rows), a.embed_field), (f"fixed{a.size}", fixed_units(rows, a.size, a.overlap), "text")]
    table, pq, first = [], {}, None
    for name, units, field in sets:
        bm = BM25Retriever(units) if ({"bm25", "hybrid"} & set(a.retrievers)) else None
        de = DenseRetriever(units, emb, "etext" if field == "embed_text" else "text") \
            if ({"dense", "hybrid"} & set(a.retrievers)) else None
        tag = "(ctx)" if field == "embed_text" else ""
        for rname in a.retrievers:
            r = {"bm25": bm, "dense": de, "hybrid": HybridRetriever(units, [bm, de]) if bm and de else None}[rname]
            label = f"{name}{tag}+{rname}"
            per = evaluate(r, qs)
            pq[label] = per
            first = first or label
            table += summarise(per, label)
            print(f"{label}: {len(units)} chunks")
    print(f"\nsplit={a.split}  questions with gold={len(pq[first])}  (no-answer excluded)\n")
    print(f"{'row':<26}{'slice':<20}{'n':>3} " + " ".join(f"{'hit@'+str(k):>7}" for k in KS) + f"{'rec@5':>8}{'MRR':>7}{'tok@5':>7}")
    for label, sl, d in table:
        if d:
            print(f"{label:<26}{sl:<20}{d['n']:>3} " + " ".join(f"{d['hit@'+str(k)]:7.2f}" for k in KS)
                  + f"{d['recall@5']:8.2f}{d['mrr']:7.2f}{d['avg_tok@5']:7.0f}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "slice", "n"] + [f"hit@{k}" for k in KS] + ["recall@5", "mrr", "avg_tok@5"])
            for label, sl, d in table:
                if d:
                    w.writerow([label, sl, d["n"]] + [round(d[f"hit@{k}"], 3) for k in KS]
                               + [round(d["recall@5"], 3), round(d["mrr"], 3), round(d["avg_tok@5"])])
    if a.misses:
        with open(a.misses, "w") as f:
            for label, per in pq.items():
                for r in per:
                    if r["hit"][5] < 1:
                        f.write(json.dumps(dict(row=label, id=r["id"], type=r["type"], language=r["language"],
                                                rr=r["rr"], top1=r["top1"])) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())