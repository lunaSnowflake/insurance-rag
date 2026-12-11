#!/usr/bin/env python3
"""Run the chosen retrieval pipeline once and save, for every question, the chunks the answer model will be shown.

    python src/rag/build_contexts.py --chunks <chunk files> --golden data/eval/golden_set.jsonl --split dev \
        --out data/eval/contexts/dev_ctx_hybrid_rerank20_top5.jsonl

Pipeline (fixed by the retrieval ablation, Run 6): clause chunks embedded as `embed_text` (breadcrumb + clause) with BGE-M3,
BM25 + dense fused with RRF, top 20 re-sorted by bge-reranker-v2-m3, keep the top K (default 5). No insurer scope, no rewrite.

Unlike retrieval_eval.py this keeps the no-answer (trap) questions, because the answer model must be tested on them.
Why a separate saved file: retrieval needs two large models and minutes of compute; answer generation only needs the text.
Saving the contexts means generation can be re-run, or its prompt compared, with identical inputs, and the models never
have to be loaded in the same process as the API calls.

File format: line 1 {"_meta": {...}}; then one line per question:
  {id, question, type, language, insurer, gold_chunks, retrieved: [chunk record, ...], gold_context: [chunk record, ...]}
`gold_context` (the gold chunks themselves) is only used by the diagnostic "oracle" row in generate_answers.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import retrieval_eval as R  # noqa: E402
from _progress import progress  # noqa: E402

KEEP = ("chunk_id", "doc_id", "insurer", "plan", "clause_number", "clause_title", "page_start", "page_end", "text")


def slim(row):
    return {k: row.get(k) for k in KEEP}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", nargs="+", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", action="store_true", help="only for the final run: the test split stays untouched until then")
    ap.add_argument("--verified-only", action="store_true")
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--embedder", default="bge-m3", choices=["bge-m3", "hash"])
    ap.add_argument("--reranker", default="bge-reranker-v2-m3", choices=["bge-reranker-v2-m3", "hash"])
    ap.add_argument("--embed-device", default=None, choices=["cpu", "mps", "cuda"])
    ap.add_argument("--rerank-device", default=None, choices=["cpu", "mps", "cuda"])
    ap.add_argument("--rerank-max-len", type=int, default=512)
    ap.add_argument("--rerank-batch", type=int, default=4)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("refusing --split test without --allow-test (the test split is for the final run only)")

    rows = R.load_chunks(a.chunks)
    by_id = {r["chunk_id"]: r for r in rows}
    qs = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    qs = [q for q in qs if q["split"] == a.split and (q.get("verified_by_human") or not a.verified_only)]
    bad = [g for q in qs for g in q["gold_chunks"] if g not in by_id]
    if bad:
        raise SystemExit(f"gold ids not in chunk files: {bad}")

    units = R.clause_units(rows)
    emb = R.HashEmbedder() if a.embedder == "hash" else R.Embedder(device=a.embed_device)
    ce = (R.HashCrossEncoder() if a.reranker == "hash"
          else R.CrossEncoder(a.rerank_device, a.rerank_max_len, a.rerank_batch))
    bm, de = R.BM25Retriever(units), R.DenseRetriever(units, emb, "etext")
    pipe = R.RerankRetriever(R.HybridRetriever(units, [bm, de]), ce, a.pool, "etext")

    emb.precompute([q["question"] for q in qs])          # every question embedded once, then BGE-M3 is released
    if a.embedder == "bge-m3":
        emb.unload()
    ce.warm()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pipeline": f"clause(embed_text)+hybrid(rrf k0=60)+rerank{a.pool}", "top": a.top, "split": a.split,
            "embedder": emb.name, "reranker": ce.name, "retrieval_version": R.VERSION, "n_questions": len(qs)}
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for q in progress(qs, desc="retrieving", unit="q"):
            top = pipe.rank(q["question"], a.top)
            rec = {k: q.get(k) for k in ("id", "question", "type", "language", "insurer", "gold_chunks")}
            rec["retrieved"] = [slim(by_id[u["id"]]) for u in top]
            rec["gold_context"] = [slim(by_id[g]) for g in q["gold_chunks"]]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(qs)} questions to {a.out}")


if __name__ == "__main__":
    main()