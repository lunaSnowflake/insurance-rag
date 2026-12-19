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
Two optional steps on top of any retriever (each is its own ablation row):
  --scope        if the question names exactly one insurer ("Niva Bupa", "ICICI Lombard"), search only that
                 document and drop the brand words from the query; if it names both or neither, search everything
  --rerank 20 50 two-stage funnel: hybrid retrieves a pool of N candidates, a cross-encoder
                 (BAAI/bge-reranker-v2-m3) reads question+chunk together and re-sorts them; the top k are kept
Latency (ms/q) is the mean wall time of one rank() call, measured after a warm-up, with no result caching.
BM25 needs nothing installed. Dense/hybrid need numpy + sentence-transformers (embeddings are cached in .cache/).
Context cost: avg_tok@5 = average size (words+punctuation) of the top-5 chunks; a hit that costs 5 windows of 512 is
not as good as one that costs 5 short clauses, so read hit@5 next to it.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import os
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE)
WORD = re.compile(r"\w+", re.UNICODE)
STOP = set("a an the of to in is are was be and or for on at by with as it its this that i my me do does can if "
           "what how which who when from under any".split())
from _progress import progress  # noqa: E402  (optional tqdm bars; no-op without tqdm)

KS = (1, 3, 5, 10)
VERSION = "r10-2026-12-13 (one-run phases, OOM auto-fallback, --per-question, --rewrites, progress bars, raw-PDF baseline set)"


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


# ---------------------------------------------------------------- raw-PDF baseline ("naive RAG" chunking)
SHINGLE = 5


def extract_pdf_text(path):
    """Plain page-by-page text with the first PDF library that is installed (pypdf, then pdfplumber, then PyMuPDF).
    Deliberately naive: no header/footer removal, no table handling, no clause structure. Returns (backend, text)."""
    try:
        import pypdf
        return "pypdf", "\n\n".join((pg.extract_text() or "") for pg in pypdf.PdfReader(str(path)).pages)
    except ImportError:
        pass
    try:
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            return "pdfplumber", "\n\n".join((pg.extract_text() or "") for pg in pdf.pages)
    except ImportError:
        pass
    try:
        import fitz
        return "pymupdf", "\n\n".join(pg.get_text() for pg in fitz.open(str(path)))
    except ImportError:
        raise SystemExit("raw-PDF baseline needs pypdf, pdfplumber or PyMuPDF installed")


def read_sources(path):
    """doc_id -> local_path from data/raw/sources.csv"""
    with open(path, newline="", encoding="utf-8") as f:
        return {r["doc_id"]: r["local_path"] for r in csv.DictReader(f)}


def _shingles(text, n=SHINGLE):
    w = WORD.findall(text.lower())
    n = max(1, min(n, len(w)))
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def raw_units(rows, doc_texts, size=512, overlap=0.10, hit_frac=0.5):
    """Fixed token windows over RAW PDF text (not our cleaned chunk text). Because the raw text has different characters
    and boundaries from our clause chunks, a window covers a gold clause chunk G when they share enough 5-word runs:
    shared >= hit_frac * min(|runs in G|, |runs in window|). Same 50% rule as fixed_units, measured on words not offsets.
    Returns (units, report) where report[doc] = (clause chunks, chunks that some window covers, mean share of each
    chunk's 5-word runs found anywhere in the raw text). A chunk no window covers can never count as a hit."""
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    units, report = [], {}
    for doc, rs in by_doc.items():
        text = doc_texts[doc]
        toks = [(m.start(), m.end()) for m in TOK.finditer(text)]
        step = max(1, int(size * (1 - overlap)))
        wins = []
        for k, i in enumerate(range(0, len(toks), step)):
            win = toks[i:i + size]
            a, b = win[0][0], win[-1][1]
            wins.append((k, text[a:b]))
            if i + size >= len(toks):
                break
        wsh = [_shingles(t) for _, t in wins]
        allsh = set().union(*wsh) if wsh else set()
        covered, found = set(), []
        cover = [dict() for _ in wins]
        for r in rs:
            g = _shingles(r["text"])
            found.append(len(g & allsh) / len(g) if g else 0.0)
            for j, w in enumerate(wsh):
                ov = len(g & w)
                if ov and ov >= hit_frac * min(len(g), len(w)):
                    cover[j][r["chunk_id"]] = 1.0
                    covered.add(r["chunk_id"])
        for (k, t), cv in zip(wins, cover):
            units.append(dict(id=f"{doc}:raw#{k}", doc=doc, text=t, etext=t, spans=cv))
        report[doc] = (len(rs), len(covered), sum(found) / len(found) if found else 0.0)
    return units, report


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

    def restrict(self, doc):
        return BM25Retriever([u for u in self.units if u["doc"] == doc])


def free_gpu_cache():
    """Hand cached-but-unused GPU blocks back (the Apple MPS allocator otherwise keeps growing across calls)."""
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def gpu_mem_gib():
    try:
        import torch
        if torch.backends.mps.is_available():
            return torch.mps.current_allocated_memory() / 2 ** 30
    except Exception:
        pass
    return None


_REPLAY = {"ms": 0.0}   # embedding time of queries embedded ahead of time and replayed from memory


class QueryCache:
    """Embed every question once, up front, remembering how long each took. Later rows replay the stored vector and
    add the stored time to their latency, so ms/q stays honest while the model can be unloaded from the GPU."""
    qcache = None
    frozen = False

    def encode_query(self, q):
        if self.qcache is None:
            self.qcache = {}
        hit = self.qcache.get(q)
        if hit is not None:
            _REPLAY["ms"] += hit[1]
            return hit[0]
        if self.frozen:
            raise RuntimeError(f"query was not embedded before the model was unloaded: {q[:60]!r}")
        t0 = time.perf_counter()
        v = self.encode([q], cache=False)[0]
        self.qcache[q] = (v, (time.perf_counter() - t0) * 1000)
        return v

    def precompute(self, queries):
        self.warm()
        uniq = list(dict.fromkeys(queries))
        for q in progress(uniq, desc="embedding questions", total=len(uniq), unit="q"):
            self.encode_query(q)
        _REPLAY["ms"] = 0.0

    def unload(self):
        self.frozen = True


class Embedder(QueryCache):
    """BGE-M3 via sentence-transformers (MPS on Apple silicon, CUDA, else CPU). Embeddings cached on disk."""
    name = "BAAI/bge-m3"

    def __init__(self, cache_dir=Path(".cache/embeddings"), device=None):
        self.cache_dir = cache_dir
        self.device = device            # None = auto (mps > cuda > cpu); "cpu" is slower but never runs out of GPU memory
        self.model = None

    def _load(self):
        import torch
        from sentence_transformers import SentenceTransformer
        dev = self.device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"loading {self.name} on {dev} ...")
        self.model = SentenceTransformer(self.name, device=dev)
        self.model.max_seq_length = 1024

    def encode(self, texts, batch_size=16, cache=True):
        import numpy as np
        key = hashlib.sha1((self.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
        f = self.cache_dir / f"{key}.npy"
        if cache and f.exists():
            return np.load(f)
        if self.model is None:
            self._load()
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 40)
        v = np.asarray(v, dtype="float32")
        free_gpu_cache()
        if cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(f, v)
        return v

    def warm(self):
        self.encode(["warm up"], cache=False)

    def unload(self):
        """Drop the model and hand its GPU memory back before the reranker is loaded."""
        self.frozen = True
        self.model = None
        gc.collect()
        free_gpu_cache()


class HashEmbedder(QueryCache):
    """Test double: bag-of-words hashed into 256 dims. Lets the plumbing be tested without downloading a model."""
    name = "hash"

    def warm(self):
        pass

    def encode(self, texts, batch_size=16, cache=True):
        import numpy as np
        v = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in tokenize(t):
                v[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-9)


class DenseRetriever(Retriever):
    def __init__(self, units, embedder, field="text", mat=None):
        super().__init__(units)
        self.emb, self.field = embedder, field
        self.mat = embedder.encode([u[field] for u in units]) if mat is None else mat
        import numpy as np
        if not np.isfinite(self.mat).all():
            raise RuntimeError("document embeddings contain NaN/inf: delete .cache/embeddings and rerun "
                               "(add --embed-device cpu if it happens again)")

    def rank(self, q, k):
        import numpy as np
        qv = self.emb.encode_query(q)
        if not np.isfinite(qv).all():
            raise RuntimeError(f"query embedding has NaN/inf for {q[:60]!r}: GPU memory problem; rerun with --embed-device cpu")
        with np.errstate(all="ignore"):     # some macOS BLAS builds raise spurious FP warnings on finite data
            sims = self.mat @ qv
        if not np.isfinite(sims).all():
            raise RuntimeError("similarity scores contain NaN/inf (BLAS problem); rerun with --embed-device cpu")
        order = sims.argsort()[::-1][:k]
        return [self.units[i] for i in order]

    def restrict(self, doc):
        idx = [i for i, u in enumerate(self.units) if u["doc"] == doc]
        return DenseRetriever([self.units[i] for i in idx], self.emb, self.field, self.mat[idx])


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

    def restrict(self, doc):
        parts = [p.restrict(doc) for p in self.parts]
        return HybridRetriever(parts[0].units, parts, self.k0, self.depth)


class CrossEncoder:
    """BAAI/bge-reranker-v2-m3: scores (question, chunk) pairs jointly. Slow per pair, so only used on a short pool."""
    name = "BAAI/bge-reranker-v2-m3"

    def __init__(self, device=None, max_length=512, batch_size=4):
        self.model, self.device, self.max_length, self.batch_size = None, device, max_length, batch_size
        self.fell_back = False

    def _load(self):
        import torch
        from sentence_transformers import CrossEncoder as CE
        dev = self.device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"loading {self.name} on {dev} (max_length={self.max_length}, batch={self.batch_size}) ...")
        self.model = CE(self.name, device=dev, max_length=self.max_length)

    def predict(self, pairs, batch_size=None):
        """Score pairs. On a GPU out-of-memory error: free the cache and halve the batch; at batch 1 move to CPU."""
        if self.model is None:
            self._load()
        bs = batch_size or self.batch_size
        while True:
            try:
                out = self.model.predict(pairs, batch_size=bs, show_progress_bar=False)
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                gc.collect()
                free_gpu_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    self.batch_size = bs
                    print(f"  reranker out of GPU memory: retrying with batch={bs}")
                elif self.device != "cpu":
                    print("  reranker still out of GPU memory at batch=1: continuing on CPU "
                          "(slower; ms/q of the rerank rows now mixes devices)")
                    self.model, self.device, self.fell_back = None, "cpu", True
                    gc.collect()
                    free_gpu_cache()
                    self._load()
                else:
                    raise
        free_gpu_cache()
        return [float(x) for x in out]

    def warm(self):
        self.predict([("warm up", "warm up")])


class HashCrossEncoder:
    """Test double: word-overlap fraction of the question found in the chunk. No model download."""
    name = "hash"

    def warm(self):
        pass

    def predict(self, pairs, batch_size=8):
        out = []
        for q, t in pairs:
            qs, ts = set(tokenize(q)), set(tokenize(t))
            out.append(len(qs & ts) / max(1, len(qs)))
        return out


class RerankRetriever(Retriever):
    """Stage 1: `base` returns a pool of `pool` candidates. Stage 2: the cross-encoder re-sorts them."""

    def __init__(self, base, ce, pool, field="text"):
        super().__init__(base.units)
        self.base, self.ce, self.pool, self.field = base, ce, pool, field

    def rank(self, q, k):
        cand = self.base.rank(q, max(self.pool, k))
        if not cand:
            return []
        sc = self.ce.predict([(q, u[self.field]) for u in cand])
        order = sorted(range(len(cand)), key=lambda i: -sc[i])[:k]
        return [cand[i] for i in order]

    def restrict(self, doc):
        return RerankRetriever(self.base.restrict(doc), self.ce, self.pool, self.field)


class RewriteRetriever(Retriever):
    """Search with an LLM-rewritten version of the question (made ahead of time by rewrite_queries.py).
    mode 'replace': the rewrite only. mode 'append': the original question followed by the rewrite. The wrapped
    retriever (and, for rerank rows, the cross-encoder) sees this new text. The rewrite's own latency is added to ms/q."""

    def __init__(self, base, mapping, mode):
        super().__init__(base.units)
        self.base, self.mapping, self.mode = base, mapping, mode

    def rank(self, q, k):
        if q not in self.mapping:
            raise RuntimeError(f"no rewrite for question {q[:60]!r}: run rewrite_queries.py for this split first")
        rw, ms = self.mapping[q]
        _REPLAY["ms"] += ms
        return self.base.rank(_rewritten(q, rw, self.mode), k)


def _rewritten(q, rw, mode):
    return rw if mode == "replace" else f"{q} {rw}"


# Brand words that identify an insurer in a question. Keys are doc_id prefixes. Add one line per new insurer.
INSURER_PATTERNS = {
    "nb-": re.compile(r"\b(niva|bupa|reassure)\b", re.I),
    "icici": re.compile(r"\b(icici|lombard)\b", re.I),
}


def _pattern_for(doc):
    for prefix, pat in INSURER_PATTERNS.items():
        if doc.startswith(prefix):
            return pat
    return None


def detect_docs(q, docs):
    """Documents whose insurer is named in the question."""
    return [d for d in docs if _pattern_for(d) and _pattern_for(d).search(q)]


def strip_brand(q, doc):
    pat = _pattern_for(doc)
    return re.sub(r"\s+", " ", pat.sub(" ", q)).strip() if pat else q


class ScopedRetriever(Retriever):
    """If exactly one insurer is named, search only its document with the brand words removed (they carry no
    information inside a single document, and BM25 over-weights them). Otherwise search everything unchanged."""

    def __init__(self, base):
        super().__init__(base.units)
        self.base = base
        self.docs = sorted({u["doc"] for u in base.units})
        self.by_doc = {d: base.restrict(d) for d in self.docs}

    def rank(self, q, k):
        hit = detect_docs(q, self.docs)
        if len(hit) == 1:
            return self.by_doc[hit[0]].rank(strip_brand(q, hit[0]), k)
        return self.base.rank(q, k)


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


def evaluate(retr, questions, desc=None):
    per = []
    todo = [q for q in questions if q["gold_chunks"]]
    for q in progress(todo, desc=desc or "questions", total=len(todo), unit="q"):
        gold = q["gold_chunks"]
        _REPLAY["ms"] = 0.0
        t0 = time.perf_counter()
        ranked = retr.rank(q["question"], max(KS))
        ms = (time.perf_counter() - t0) * 1000 + _REPLAY["ms"]
        hit, rec, rr = score_question(ranked, gold)
        cost = sum(len(TOK.findall(u["text"])) for u in ranked[:5]) / max(1, len(ranked[:5]))
        per.append(dict(id=q["id"], type=q["type"], language=q["language"], author=q.get("author", "?"),
                        ngold="1" if len(gold) == 1 else "2+", hit=hit, rec=rec, rr=rr, cost=cost, ms=ms,
                        top1=ranked[0]["id"] if ranked else ""))
    return per


def pool_ceiling(retr, questions, n):
    """Best a reranker could possibly do with a pool of n: share of questions with any / all gold chunks in the
    retriever's top n. If this is low, a bigger pool is needed before reranking can help."""
    anyhit = full = total = 0
    for q in questions:
        gold = q["gold_chunks"]
        if not gold:
            continue
        got = {g for u in retr.rank(q["question"], n) for g in gold if g in u["spans"]}
        total += 1
        anyhit += bool(got)
        full += len(got) == len(gold)
    return anyhit / max(1, total), full / max(1, total)


def per_question_records(label, per):
    """One flat record per (row, question): the raw 0/1 and rank scores that summarise() averages. These are what
    src/eval/compare_rows.py needs to put confidence intervals on the averages and to compare two rows question by question."""
    out = []
    for r in per:
        d = dict(row=label, id=r["id"], type=r["type"], language=r["language"], author=r["author"], ngold=r["ngold"])
        for k in KS:
            d[f"hit@{k}"] = r["hit"][k]
        d["recall@5"] = r["rec"][5]
        d["full@5"] = 1.0 if r["rec"][5] >= 1.0 else 0.0
        d["full@10"] = 1.0 if r["rec"][10] >= 1.0 else 0.0
        d["mrr"] = r["rr"]
        d["top1"] = r["top1"]
        out.append(d)
    return out


def summarise(per, label):
    def agg(rows):
        n = len(rows)
        if not n:
            return None
        d = {f"hit@{k}": sum(r["hit"][k] for r in rows) / n for k in KS}
        d["recall@5"] = sum(r["rec"][5] for r in rows) / n
        d["full@5"] = sum(r["rec"][5] >= 1.0 for r in rows) / n      # ALL gold chunks of the question in the top 5
        d["full@10"] = sum(r["rec"][10] >= 1.0 for r in rows) / n
        d["mrr"] = sum(r["rr"] for r in rows) / n
        d["avg_tok@5"] = sum(r["cost"] for r in rows) / n
        d["ms"] = sum(r["ms"] for r in rows) / n
        d["n"] = n
        return d
    out = [(label, "all", agg(per))]
    for key in ("type", "language", "author", "ngold"):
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
    ap.add_argument("--sets", nargs="+", default=["clause", "fixed"], choices=["clause", "fixed", "raw"],
                    help="clause = our chunks; fixed = our text cut into windows; raw = windows over raw PDF text (naive baseline)")
    ap.add_argument("--pdf-root", type=Path, default=Path("data/raw"), help="folder the sources.csv local_path values are relative to")
    ap.add_argument("--sources", type=Path, default=Path("data/raw/sources.csv"))
    ap.add_argument("--scope", action="store_true", help="add insurer-scoped rows (+scope)")
    ap.add_argument("--rerank", nargs="+", type=int, default=[], metavar="POOL",
                    help="add hybrid+rerank rows with these candidate pool sizes, e.g. --rerank 20 50")
    ap.add_argument("--embed-device", default=None, choices=["cpu", "mps", "cuda"],
                    help="default: auto. Use cpu if the GPU runs out of memory (slower, always works)")
    ap.add_argument("--rerank-device", default=None, choices=["cpu", "mps", "cuda"])
    ap.add_argument("--rerank-max-len", type=int, default=512, help="token limit per (question, chunk) pair")
    ap.add_argument("--rerank-batch", type=int, default=4)
    ap.add_argument("--reranker", default="bge-reranker-v2-m3", choices=["bge-reranker-v2-m3", "hash"])
    ap.add_argument("--embed-field", default="text", choices=["text", "embed_text"],
                    help="what the clause row embeds; embed_text = breadcrumb/contextual version")
    ap.add_argument("--verified-only", action="store_true", help="skip rows with verified_by_human false")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--misses", type=Path, help="write per-question misses (hit@5 = 0) of every row here")
    ap.add_argument("--rewrites", type=Path, help="file from rewrite_queries.py: adds '+rw' rows that search with the rewritten question")
    ap.add_argument("--rewrite-mode", nargs="+", default=["append"], choices=["replace", "append"],
                    help="replace: rewrite only (row suffix +rw); append: original + rewrite (row suffix +rw+orig)")
    ap.add_argument("--per-question", type=Path, dest="per_question",
                    help="write one JSON line per (row, question) with every metric; input for src/eval/compare_rows.py")
    a = ap.parse_args(argv)
    print(f"retrieval_eval {VERSION}")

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

    rewrites = None
    if a.rewrites:
        from rewrite_queries import load_rewrites
        rmeta, rewrites = load_rewrites(a.rewrites)
        missing = [q["id"] for q in qs if q["gold_chunks"] and q["question"] not in rewrites]
        if missing:
            raise SystemExit(f"{a.rewrites} has no rewrite for {len(missing)} questions of this split (e.g. {missing[:5]}); "
                             "run rewrite_queries.py with the same --split / --verified-only")
        print(f"rewrites: {rmeta.get('provider')} {rmeta.get('model')} prompt {rmeta.get('prompt_id')} "
              f"({len(rewrites)} questions)")

    emb = HashEmbedder() if a.embedder == "hash" else Embedder(device=a.embed_device)
    ce = HashCrossEncoder() if a.reranker == "hash" else CrossEncoder(a.rerank_device, a.rerank_max_len, a.rerank_batch)
    all_sets = {"clause": ("clause", clause_units(rows), a.embed_field),
                "fixed": (f"fixed{a.size}", fixed_units(rows, a.size, a.overlap), "text")}
    if "raw" in a.sets:
        src = read_sources(a.sources)
        texts_by_doc, backend = {}, None
        for d in sorted({r["doc_id"] for r in rows}):
            if d not in src or not (a.pdf_root / src[d]).is_file():
                raise SystemExit(f"raw baseline: no PDF for doc_id {d!r} under {a.pdf_root} (see {a.sources})")
            backend, texts_by_doc[d] = extract_pdf_text(a.pdf_root / src[d])
        runits, rep_ = raw_units(rows, texts_by_doc, a.size, a.overlap)
        print(f"raw PDF text via {backend}: {len(runits)} windows of {a.size} tokens")
        for d, (n, cov, share) in sorted(rep_.items()):
            print(f"  {d}: {cov}/{n} clause chunks are covered by some window; on average {share:.0%} of a chunk's "
                  "5-word runs appear in the raw text" + ("   <-- LOW: text extraction differs a lot, read the README caveat"
                                                         if cov / n < 0.9 or share < 0.8 else ""))
        all_sets["raw"] = (f"raw{a.size}", runits, "text")
    sets = [all_sets[n] for n in a.sets]
    need_bm = bool({"bm25", "hybrid"} & set(a.retrievers)) or bool(a.rerank)
    need_de = bool({"dense", "hybrid"} & set(a.retrievers)) or bool(a.rerank)

    # ---- Phase 0: build every retriever (document embeddings come from the disk cache after the first run)
    variants, hybrids = [], {}          # variants: (label, retriever, needs_reranker, n_chunks)
    for name, units, field in sets:
        f = "etext" if field == "embed_text" else "text"
        bm = BM25Retriever(units) if need_bm else None
        de = DenseRetriever(units, emb, f) if need_de else None
        hy = HybridRetriever(units, [bm, de]) if bm and de else None
        hybrids[name] = hy
        tag = "(ctx)" if field == "embed_text" else ""
        base = [(r, {"bm25": bm, "dense": de, "hybrid": hy}[r], False) for r in a.retrievers]
        base += [(f"hybrid+rerank{n}", RerankRetriever(hy, ce, n, f), True) for n in a.rerank]
        if rewrites is not None:
            suffix = {"replace": "+rw", "append": "+rw+orig"}
            base += [(lab + suffix[m], RewriteRetriever(r, rewrites, m), nce)
                     for m in dict.fromkeys(a.rewrite_mode) for lab, r, nce in list(base) if "+rw" not in lab]
        if a.scope:
            base += [(lab.replace("hybrid+", "hybrid+scope+") if lab.startswith("hybrid+") else lab + "+scope",
                      ScopedRetriever(r), nce) for lab, r, nce in list(base) if "+rw" not in lab]
        variants += [(f"{name}{tag}+{lab}", r, nce, len(units)) for lab, r, nce in base]

    # ---- Phase 1: embed every question once (plus the brand-stripped versions that +scope will ask for)
    if need_de:
        docs = sorted({r["doc_id"] for r in rows})
        texts = []
        for q in qs:
            if not q["gold_chunks"]:
                continue
            texts.append(q["question"])
            if rewrites is not None:
                texts += [_rewritten(q["question"], rewrites[q["question"]][0], m) for m in a.rewrite_mode]
            hit = detect_docs(q["question"], docs)
            if a.scope and len(hit) == 1:
                texts.append(strip_brand(q["question"], hit[0]))
        print(f"embedding {len(set(texts))} distinct questions once ...")
        emb.precompute(texts)

    # ---- Phase 2: every row that does not need the reranker (BM25, dense, hybrid, +scope)
    pq, first = {}, variants[0][0]

    def run(label, r, n_chunks):
        pq[label] = evaluate(r, qs, desc=label)
        mem = gpu_mem_gib()
        print(f"{label}: {n_chunks} chunks" + (f"   [gpu {mem:.1f} GiB]" if mem is not None else ""))

    for label, r, nce, n_chunks in variants:
        if not nce:
            run(label, r, n_chunks)
    if a.rerank:
        print("\npool ceiling (share of questions whose gold chunk(s) are inside the candidate pool; "
              "reranking cannot beat this):")
        for name, units, field in sets:
            for lab, r in [("hybrid", hybrids[name])] + ([("hybrid+scope", ScopedRetriever(hybrids[name]))] if a.scope else []):
                for n in sorted(set(a.rerank)):
                    ah, fu = pool_ceiling(r, qs, n)
                    print(f"  {name:<10}{lab:<14} pool {n:>3}: any-gold {ah:.2f}   all-gold {fu:.2f}")

    # ---- Phase 3: unload BGE-M3, then load the reranker and run the rerank rows
    if any(nce for _, _, nce, _ in variants):
        if need_de:
            emb.unload()
            mem = gpu_mem_gib()
            print("\nBGE-M3 unloaded" + (f"   [gpu {mem:.1f} GiB]" if mem is not None else "") + "; loading reranker ...")
        ce.warm()
        for label, r, nce, n_chunks in variants:
            if nce:
                run(label, r, n_chunks)
        if getattr(ce, "fell_back", False):
            print("NOTE: the reranker ran out of GPU memory and finished on the CPU; its ms/q mixes devices.")

    table = []
    for label, r, nce, n_chunks in variants:
        table += summarise(pq[label], label)
    LW = max(26, max(len(l) for l in pq) + 2)
    print(f"\nsplit={a.split}  questions with gold={len(pq[first])}  (no-answer excluded)\n")
    print(f"{'row':<{LW}}{'slice':<20}{'n':>3} " + " ".join(f"{'hit@'+str(k):>7}" for k in KS)
          + f"{'rec@5':>8}{'full@5':>7}{'MRR':>7}{'tok@5':>7}{'ms/q':>8}")
    for label, sl, d in table:
        if d:
            print(f"{label:<{LW}}{sl:<20}{d['n']:>3} " + " ".join(f"{d['hit@'+str(k)]:7.2f}" for k in KS)
                  + f"{d['recall@5']:8.2f}{d['full@5']:7.2f}{d['mrr']:7.2f}{d['avg_tok@5']:7.0f}{d['ms']:8.0f}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "slice", "n"] + [f"hit@{k}" for k in KS] + ["recall@5", "full@5", "full@10", "mrr", "avg_tok@5", "ms_per_q"])
            for label, sl, d in table:
                if d:
                    w.writerow([label, sl, d["n"]] + [round(d[f"hit@{k}"], 3) for k in KS]
                               + [round(d["recall@5"], 3), round(d["full@5"], 3), round(d["full@10"], 3), round(d["mrr"], 3), round(d["avg_tok@5"]), round(d["ms"], 1)])
    if a.per_question:
        a.per_question.parent.mkdir(parents=True, exist_ok=True)
        with open(a.per_question, "w") as f:
            for label, per in pq.items():
                for rec in per_question_records(label, per):
                    f.write(json.dumps(rec) + "\n")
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