#!/usr/bin/env python3
"""Read the retrieval trace: where gold chunks are lost, which questions lose them, and what context expansion would recover.

    python src/rag/miss_report.py --trace data/eval/contexts/dev_v6_trace.jsonl --chunks data/processed/*.chunks.jsonl \
        --golden data/eval/golden_set.jsonl --contexts data/eval/contexts/dev_v6_top5.jsonl \
        --answers data/eval/answers/dev_v6_retrieved_ghelium.jsonl --out-csv data/eval/judge/miss_to_read.csv

Covers questions with gold chunks (answerable and partly answerable). Sections:
  1. funnel        how many questions have any / all gold at each stage (bm25-200, dense-200, fused-50, pool-20, top-5)
  2. loss stage    for every gold chunk NOT in the top 5, the first stage that lost it
  3. who loses     full@5 by type, language, number of gold chunks, split-clause / table gold, question length
  4. replaced by   what sits at rank 1 when it is not gold
  5. expansion     (5b: full@k for k = 3..20 and the effect of a bigger pool) what the top 5 would cover if each chunk also brought (E1) its split-clause parts, (E2) its siblings under the
                   same parent clause (parents with at most --cap children): coverage against extra text shown
  6. answers       (with --answers) abstain rate when the gold is fully shown / partly / missing
  7. signal        reranker top-1 score by group: is retrieval confidence usable as a gate?
Chunk ids carry the structure: `doc:6.2.1`, `doc:7#1` (a split part of clause 7), `doc:table-p8-1`, `doc:f.ii/some-title`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402

WORDS = re.compile(r"\w+", re.UNICODE)
STAGES = ("found in top 5", "reranker demoted it (in the pool of 20, ranked 6-20)", "outside the rerank pool (fused rank 21-50)",
          "weak in fusion (only deeper than 50, within 200 in one retriever)", "never surfaced (in neither retriever's top 200)")


def base_id(cid):
    return cid.split("#", 1)[0]


def parent_id(cid):
    """Parent clause of a chunk id, or None. 'd:6.2.1' -> 'd:6.2'; 'd:f.ii/title' -> 'd:f.ii'; 'd:7#1' -> 'd' + '' (None); 'd:table-p8-1' -> None."""
    doc, _, rest = base_id(cid).partition(":")
    if not rest or rest.startswith("table-"):
        return None
    if "/" in rest:
        return f"{doc}:{rest.rsplit('/', 1)[0]}"
    return f"{doc}:{rest.rsplit('.', 1)[0]}" if "." in rest else None


def doc_of(cid):
    return cid.split(":", 1)[0]


def words(text):
    return len(WORDS.findall(text))


def stage(g, top5):
    """First stage that lost gold chunk `g` (a trace entry of gold[g]); 0..4 index into STAGES."""
    if g["id"] in top5:
        return 0
    if g["rerank"] is not None:
        return 1
    if g["fused"] is not None:
        return 2
    if g["bm25"] is not None or g["dense"] is not None:
        return 3
    return 4


def expand(top5, by_id, children, mode, cap):
    """The set of chunk ids shown if every top-5 chunk also brought its extra parts. mode: None | 'e1' | 'e2'."""
    out = set(top5)
    if mode is None:
        return out
    for c in top5:
        if mode in ("e1", "e2"):
            out |= {x for x in children.get(("base", base_id(c)), ())}
        if mode == "e2":
            p = parent_id(c)
            sib = children.get(("parent", p), ()) if p else ()
            if 0 < len(sib) <= cap:
                out |= set(sib)
    return out


def index_chunks(rows):
    by_id = {r["chunk_id"]: r for r in rows}
    ch = defaultdict(set)
    for cid in by_id:
        ch[("base", base_id(cid))].add(cid)
        p = parent_id(cid)
        if p:
            ch[("parent", p)].add(cid)
    return by_id, ch


def analyse(trace, by_id, children, golden, cap=6):
    """-> list of per-question dicts for questions with gold chunks."""
    out = []
    for qid, t in trace.items():
        q = golden.get(qid)
        if not q or not q["gold_chunks"]:
            continue
        gold = q["gold_chunks"]
        top5 = set(t["top5"])
        stg = {g: stage({**t["gold"][g], "id": g}, top5) for g in gold}
        have = [g for g in gold if g in top5]
        shown = {m: expand(t["top5"], by_id, children, m, cap) for m in (None, "e1", "e2")}
        top1 = t["top5"][0] if t["top5"] else None
        rep = "gold" if top1 in gold else ("none" if not top1 else (
            "same clause, other part" if any(base_id(top1) == base_id(g) for g in gold) else (
                "same document, other clause" if any(doc_of(top1) == doc_of(g) for g in gold) else "other document")))
        out.append({"id": qid, "type": q["type"], "language": q["language"], "question": q["question"], "gold": gold, "stages": stg,
                    "n_have": len(have), "full": len(have) == len(gold), "any": bool(have),
                    "any_split": any("#" in g for g in gold), "any_table": any(":table-" in g for g in gold),
                    "gold_words": max(words(by_id[g]["text"]) for g in gold if g in by_id) if any(g in by_id for g in gold) else 0,
                    "q_tokens": t["q_tokens"], "top1_kind": rep, "top1": top1,
                    "in_pool": sum(t["gold"][g]["rerank"] is not None for g in gold), "in_fused": sum(t["gold"][g]["fused"] is not None for g in gold),
                    "in_deep": sum(any(t["gold"][g][k] is not None for k in ("bm25", "dense")) for g in gold),
                    "cov": {m: sum(g in s for g in gold) for m, s in shown.items()},
                    "extra_words": {m: sum(words(by_id[c]["text"]) for c in s - set(t["top5"]) if c in by_id) for m, s in shown.items()},
                    "rr": [t["gold"][g]["rerank"] for g in gold], "fu": [t["gold"][g]["fused"] for g in gold],
                    "top1_score": t["pool_scores"][0] if t["pool_scores"] else None})
    return out


def pct(k, n):
    return f"{k}/{n} = {k / n:.2f}" if n else "n/a"


def report(rows, trace, golden, answers=None, out=print):
    n = len(rows)
    ng = lambda r: len(r["gold"])  # noqa: E731
    out(f"\nquestions with gold chunks: {n}  (answerable and partly answerable)")
    out("\n1. FUNNEL (questions with ALL gold / ANY gold present at each stage)")
    for name, key in (("bm25 or dense top 200", "in_deep"), ("fused top 50", "in_fused"), ("rerank pool of 20", "in_pool")):
        out(f"   {name:<26} all {pct(sum(r[key] == ng(r) for r in rows), n):<14} any {pct(sum(r[key] > 0 for r in rows), n)}")
    out(f"   {'top 5 (shown to model)':<26} all {pct(sum(r['full'] for r in rows), n):<14} any {pct(sum(r['any'] for r in rows), n)}")
    c = Counter(s for r in rows for g, s in r["stages"].items())
    tot = sum(c.values())
    out(f"\n2. WHERE EACH GOLD CHUNK IS LOST ({tot} gold chunks)")
    for i, name in enumerate(STAGES):
        out(f"   {name:<66} {c[i]:>4}  {c[i] / tot:.2f}")
    out("\n3. WHO LOSES (full@5 = all gold chunks in the top 5)")
    buckets = {"type": lambda r: r["type"], "language": lambda r: r["language"], "gold chunks": lambda r: "1" if ng(r) == 1 else "2+",
               "split-clause gold": lambda r: "yes" if r["any_split"] else "no", "table gold": lambda r: "yes" if r["any_table"] else "no",
               "longest gold chunk (words)": lambda r: "<=150" if r["gold_words"] <= 150 else ("151-400" if r["gold_words"] <= 400 else ">400"),
               "question length (tokens)": lambda r: "<=60" if r["q_tokens"] <= 60 else ("61-150" if r["q_tokens"] <= 150 else ">150")}
    for title, f in buckets.items():
        out(f"   by {title}:")
        groups = defaultdict(list)
        for r in rows:
            groups[f(r)].append(r)
        for k in sorted(groups):
            g = groups[k]
            out(f"      {k:<10} n={len(g):<4} full@5 {sum(r['full'] for r in g) / len(g):.2f}   any@5 {sum(r['any'] for r in g) / len(g):.2f}")
    miss = [r for r in rows if not r["full"]]
    k = Counter(r["top1_kind"] for r in miss if r["top1_kind"] != "gold")
    out(f"\n4. WHAT IS AT RANK 1 WHEN THE GOLD IS NOT FULLY SHOWN ({len(miss)} questions; rank 1 was gold in {sum(r['top1_kind'] == 'gold' for r in miss)})")
    for name, v in k.most_common():
        out(f"   {name:<30} {v}")
    out("\n5. EXPANSION: coverage of gold if each top-5 chunk also brought extra chunks")
    names = {None: "top 5 as now", "e1": "E1 + split-clause parts", "e2": "E2 + siblings under the same parent (capped)"}
    for m in (None, "e1", "e2"):
        full = sum(r["cov"][m] == ng(r) for r in rows)
        any_ = sum(r["cov"][m] > 0 for r in rows)
        ew = statistics.mean(r["extra_words"][m] for r in rows)
        out(f"   {names[m]:<44} full {pct(full, n):<13} any {pct(any_, n):<13} extra words shown per question (mean) {ew:.0f}")
    out("\n5b. HOW MUCH WOULD MORE CHUNKS HELP? (from the same trace: gold ranks after the cross-encoder, pool of 20)")
    two = [r for r in rows if ng(r) > 1]
    for k in (3, 5, 8, 10, 15, 20):
        full = sum(all(x is not None and x <= k for x in r["rr"]) for r in rows)
        any_ = sum(any(x is not None and x <= k for x in r["rr"]) for r in rows)
        f2 = sum(all(x is not None and x <= k for x in r["rr"]) for r in two)
        out(f"   top {k:<3} full {pct(full, n):<13} any {pct(any_, n):<13} full among questions with 2+ gold chunks {pct(f2, len(two))}")
    out("   ceiling if the rerank pool were bigger (gold within fused rank N; the cross-encoder could still demote it):")
    for N in (20, 30, 50):
        full = sum(all(x is not None and x <= N for x in r["fu"]) for r in rows)
        out(f"      fused top {N:<3} full {pct(full, n)}")
    if answers:
        out("\n6. DID THE MODEL ABSTAIN? (answer file given)")
        for name, sel in (("gold fully shown", lambda r: r["full"]), ("gold partly shown", lambda r: r["any"] and not r["full"]),
                          ("no gold shown", lambda r: not r["any"])):
            g = [r for r in rows if sel(r) and r["id"] in answers]
            ab = sum(answers[r["id"]]["parsed"]["abstain"] for r in g)
            out(f"   {name:<20} n={len(g):<4} abstained {pct(ab, len(g))}")
    out("\n7. SIGNAL: reranker score of the best candidate (cross-encoder score, higher = more sure)")
    groups = {"gold fully shown": [r["top1_score"] for r in rows if r["full"] and r["top1_score"] is not None],
              "gold not fully shown": [r["top1_score"] for r in rows if not r["full"] and r["top1_score"] is not None],
              "trap questions": [t["pool_scores"][0] for qid, t in trace.items() if qid in golden and not golden[qid]["gold_chunks"] and t["pool_scores"]]}
    for name, v in groups.items():
        if v:
            q = statistics.quantiles(v, n=4) if len(v) >= 4 else [min(v), statistics.median(v), max(v)]
            out(f"   {name:<22} n={len(v):<4} median {statistics.median(v):.2f}   quartiles {q[0]:.2f} / {q[-1]:.2f}")
    return c


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "language", "question", "gold_chunks", "stage_lost", "gold_in_top5", "top1", "top1_kind",
                    "covered_by_E1", "covered_by_E2", "why_hand_note"])
        for r in rows:
            if r["full"]:
                continue
            lost = "; ".join(f"{g}: {STAGES[s].split(' (')[0]}" for g, s in r["stages"].items() if s)
            w.writerow([r["id"], r["type"], r["language"], r["question"][:300], " | ".join(r["gold"]), lost, f"{r['n_have']}/{len(r['gold'])}",
                        r["top1"], r["top1_kind"], r["cov"]["e1"] == len(r["gold"]), r["cov"]["e2"] == len(r["gold"]), ""])


def load_jsonl_by_id(path):
    d = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            x = json.loads(line)
            if "_meta" not in x:
                d[x["id"]] = x
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--chunks", nargs="+", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--contexts", type=Path, help="checks that the trace's top 5 equals the saved contexts")
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--cap", type=int, default=6, help="E2 adds siblings only for parents with at most this many children")
    ap.add_argument("--out-csv", type=Path, help="the questions whose gold is not fully shown, to read by hand")
    a = ap.parse_args(argv)
    for p in [a.trace, a.golden, *a.chunks] + ([a.contexts] if a.contexts else []) + ([a.answers] if a.answers else []):
        if not p.exists():
            raise SystemExit(f"file not found: {p}")
    trace = load_jsonl_by_id(a.trace)
    golden = load_jsonl_by_id(a.golden)
    rows_c = [json.loads(l) for p in a.chunks for l in open(p, encoding="utf-8") if l.strip()]
    by_id, ch = index_chunks(rows_c)
    if a.contexts:
        _, recs = G.load_contexts(a.contexts)
        diff = [r["id"] for r in recs if r["id"] in trace and [c["chunk_id"] for c in r["retrieved"]] != trace[r["id"]]["top5"]]
        print(f"trace top 5 vs saved contexts: {len(recs) - len(diff)} of {len(recs)} identical" + (f"; differ: {diff[:12]}" if diff else ""))
    answers = G.load_answers(a.answers)[1] if a.answers else None
    rows = analyse(trace, by_id, ch, golden, a.cap)
    report(rows, trace, golden, answers)
    if a.out_csv:
        write_csv(rows, a.out_csv)
        print(f"\nquestions to read by hand -> {a.out_csv}")


if __name__ == "__main__":
    main()