#!/usr/bin/env python3
"""Trace where each gold chunk is found (or lost) inside the frozen retrieval pipeline. Run once on dev; read with miss_report.py.

    python src/rag/trace_retrieval.py --chunks data/processed/*.chunks.jsonl --golden data/eval/golden_set.jsonl --split dev \
        --out data/eval/contexts/dev_v6_trace.jsonl

Same pipeline as build_contexts.py (clause chunks embedded as embed_text, BM25 + dense fused by RRF with depth 50, top 20 re-sorted by
bge-reranker-v2-m3, top 5 kept). For every question (trap questions too) it saves:
  gold   {chunk id: {bm25, dense, fused, rerank}}  rank of that gold chunk at each stage (1 = best), None if not found there:
                  bm25 / dense  rank in that retriever's own list, looked at down to depth 200
                  fused         rank in the fused list the pipeline really uses (depth 50)
                  rerank        rank after the cross-encoder, only for chunks in the pool of 20
  pool, pool_scores   the 20 candidates in reranked order and their cross-encoder scores (a retrieval-confidence signal)
  top5            what the answer model was shown (should equal `retrieved` in the contexts file; miss_report.py checks)
  q_tokens        question length in tokens (rough: word and punctuation pieces)
Nothing is tuned here; it only records. The test split is refused without --allow-test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import retrieval_eval as R  # noqa: E402
from _progress import progress  # noqa: E402

DEEP = 200


def rank_of(units, gold):
    """{gold id: 1-based rank in `units` (a ranked list of unit dicts)}; absent ids are left out."""
    pos = {u["id"]: r for r, u in enumerate(units, 1)}
    return {g: pos[g] for g in gold if g in pos}


def trace_one(question, gold, bm, de, hybrid, ce, pool=20, top=5, field="etext"):
    """One question through every stage. bm, de, hybrid, ce are the pipeline's own objects (hash stand-ins work in tests)."""
    bm_r = rank_of(bm.rank(question, DEEP), gold)
    de_r = rank_of(de.rank(question, DEEP), gold)
    fused = hybrid.rank(question, hybrid.depth)
    fu_r = rank_of(fused, gold)
    cand = fused[:pool]
    sc = ce.predict([(question, u[field]) for u in cand]) if cand else []
    order = sorted(range(len(cand)), key=lambda i: -sc[i])
    ranked = [cand[i] for i in order]
    rr_r = rank_of(ranked, gold)
    return {"gold": {g: {"bm25": bm_r.get(g), "dense": de_r.get(g), "fused": fu_r.get(g), "rerank": rr_r.get(g)} for g in gold},
            "pool": [u["id"] for u in ranked], "pool_scores": [round(float(sc[i]), 4) for i in order],
            "top5": [u["id"] for u in ranked[:top]], "q_tokens": len(R.TOK.findall(question))}


def resume_state(path, want):
    """(ids already traced, kept lines) from an existing trace, or (set(), None) when there is no file. A half-written last line is dropped
    (the file is rewritten without it). Refuses a file whose settings differ from `want`, so two configurations are never mixed."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return set(), None
    good, meta, ids = [], None, set()
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
        except ValueError:
            break
        if "_meta" in d:
            meta = d["_meta"]
        elif "id" in d:
            ids.add(d["id"])
        good.append(line if line.endswith("\n") else line + "\n")
    if meta is None:
        raise SystemExit(f"{path} has no _meta line; cannot resume (delete it to start again)")
    diff = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if diff:
        raise SystemExit(f"{path} was made with different settings {diff}; cannot resume (delete it or change --out)")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(good), encoding="utf-8")
    tmp.replace(path)
    return ids, good


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", nargs="+", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--depth", type=int, default=50, help="depth of each retriever's list that RRF fuses (default 50, the frozen pipeline); --pool cannot exceed it")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--embedder", default="bge-m3", choices=["bge-m3", "hash"])
    ap.add_argument("--reranker", default="bge-reranker-v2-m3", choices=["bge-reranker-v2-m3", "hash"])
    ap.add_argument("--embed-device", default=None, choices=["cpu", "mps", "cuda"])
    ap.add_argument("--rerank-device", default=None, choices=["cpu", "mps", "cuda"])
    ap.add_argument("--rerank-max-len", type=int, default=512)
    ap.add_argument("--rerank-batch", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="if --out exists, keep the questions already traced and do only the rest (refused if its settings differ)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.pool > a.depth:
        raise SystemExit(f"--pool {a.pool} is larger than --depth {a.depth}: the fused list is only {a.depth} long")
    if a.split == "test" and not a.allow_test:
        raise SystemExit("refusing --split test without --allow-test (the test split is for the final run only)")
    rows = R.load_chunks(a.chunks)
    ids = {r["chunk_id"] for r in rows}
    qs = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    qs = [q for q in qs if q["split"] == a.split]
    bad = [g for q in qs for g in q["gold_chunks"] if g not in ids]
    if bad:
        raise SystemExit(f"gold ids not in chunk files: {bad}")
    units = R.clause_units(rows)
    emb = R.HashEmbedder() if a.embedder == "hash" else R.Embedder(device=a.embed_device)
    ce = (R.HashCrossEncoder() if a.reranker == "hash" else R.CrossEncoder(a.rerank_device, a.rerank_max_len, a.rerank_batch))
    want = {"split": a.split, "pool": a.pool, "depth": a.depth, "deep": DEEP, "embedder": emb.name, "reranker": ce.name,
            "retrieval_version": R.VERSION, "n_questions": len(qs)}
    done, kept = resume_state(a.out, want) if a.resume else (set(), None)
    todo = [q for q in qs if q["id"] not in done]
    if a.resume and kept is not None:
        print(f"resume: {len(done)} of {len(qs)} questions already in {a.out}; {len(todo)} to do")
        if not todo:
            print("nothing to do: the trace is complete")
            return
    bm, de = R.BM25Retriever(units), R.DenseRetriever(units, emb, "etext")
    hy = R.HybridRetriever(units, [bm, de], depth=a.depth)
    emb.precompute([q["question"] for q in todo])
    if a.embedder == "bge-m3":
        emb.unload()
    ce.warm()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    resuming = kept is not None and bool(done)
    with open(a.out, "a" if resuming else "w", encoding="utf-8") as f:
        if not resuming:
            f.write(json.dumps({"_meta": want}) + "\n")
        for q in progress(todo, desc="tracing", unit="q"):
            rec = trace_one(q["question"], q["gold_chunks"], bm, de, hy, ce, a.pool, a.top)
            f.write(json.dumps({"id": q["id"], "type": q["type"], "language": q["language"], **rec}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"wrote {len(todo)} questions to {a.out} ({len(done)} were already there; {len(qs)} in total)")


if __name__ == "__main__":
    main()