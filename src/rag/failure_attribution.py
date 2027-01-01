#!/usr/bin/env python3
"""Retrieval or model? Cross each dev answerable question's retrieval state (is the gold evidence in what the model saw?) with what the model did. No model calls.

    python src/rag/failure_attribution.py --golden data/eval/golden_set.jsonl --answers data/eval/answers/dev_v6_retrieved_ghelium.jsonl \
        --judged data/eval/judge/dev_retrieved_ghelium.jsonl --trace data/eval/contexts/dev_v6_trace.jsonl --out-csv data/eval/judge/failure_attribution.csv

Retrieval state per question, from the trace's top5 (what the model was shown): all = every gold chunk is in the top 5, some = at least one but not all, none = no gold chunk.
Outcome: abstained, correct, partial, wrong (judge v1). Partly answerable and trap questions are left out. Rows with `none` or `some` that fail point at retrieval;
rows with `all` that fail point at the model or prompt. Reading only: nothing is tuned and no rule here changes the system.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import risk_coverage as RC

OUT = ["abstain", "correct", "partial", "wrong"]
STATES = ["all", "some", "none"]


def state(gold, top5):
    hit = [g in set(top5) for g in gold]
    return "all" if all(hit) else ("some" if any(hit) else "none")


def table(golden, rows, trace):
    t = {s: {o: [] for o in OUT} for s in STATES}
    for r in rows:
        if r["group"] != "answerable":
            continue
        st = state(golden[r["id"]]["gold_chunks"], (trace.get(r["id"]) or {}).get("top5", []))
        t[st][r["outcome"]].append(r["id"])
    return t


def where_lost(golden, rows, trace):
    """For every gold chunk missing from the top 5 of an answerable question: where was it?"""
    names = ["rank 6-10 after rerank", "rank 11-20 (in pool, reranker put it low)", "outside pool, in fused top 50", "outside fused 50, found deeper by one retriever", "not found at depth 200"]
    cnt = {n: 0 for n in names}
    for r in rows:
        if r["group"] != "answerable":
            continue
        for gid, st in ((trace.get(r["id"]) or {}).get("gold") or {}).items():
            rr = st.get("rerank")
            if rr is not None and rr <= 5:
                continue
            if rr is not None:
                cnt[names[0] if rr <= 10 else names[1]] += 1
            elif st.get("fused") is not None:
                cnt[names[2]] += 1
            elif st.get("bm25") is not None or st.get("dense") is not None:
                cnt[names[3]] += 1
            else:
                cnt[names[4]] += 1
    return cnt


def full_at_k(rows, trace, ks=(5, 7, 10, 20, 50)):
    qs = [r["id"] for r in rows if r["group"] == "answerable" and (trace.get(r["id"]) or {}).get("gold")]
    out = {}
    for k in ks:
        out[k] = sum(all(st.get("rerank") is not None and st["rerank"] <= k for st in trace[i]["gold"].values()) for i in qs) / len(qs) if qs else None
    return out, len(qs)


def pool_ceiling(rows, trace, ns=(20, 50, 100, 200)):
    """Share of answerable questions whose gold chunks ALL lie in the top N of BM25 or of the dense retriever (an upper bound for any pool built from them, before fusion and reranking)."""
    qs = [r["id"] for r in rows if r["group"] == "answerable" and (trace.get(r["id"]) or {}).get("gold")]

    def ok(st, n):
        return any(v is not None and v <= n for v in (st.get("bm25"), st.get("dense")))
    return {n: (sum(all(ok(st, n) for st in trace[i]["gold"].values()) for i in qs) / len(qs) if qs else None) for n in ns}, len(qs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("golden", "answers", "judged", "trace"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--out-csv", type=Path)
    a = ap.parse_args(argv)
    for p in (a.golden, a.answers, a.judged, a.trace):
        if not p.exists():
            raise SystemExit(f"file not found: {p}")
    _, g = RC.load_jsonl(a.golden); _, an = RC.load_jsonl(a.answers); _, j = RC.load_jsonl(a.judged); _, tr = RC.load_jsonl(a.trace)
    rows, _ = RC.build(g, an, j, tr, "dev")
    t = table(g, rows, tr)
    n = sum(len(v) for s in t.values() for v in s.values())
    print(f"{n} dev answerable questions\n\n{'gold in top 5':>14} {'n':>5}" + "".join(f"{o:>10}" for o in OUT) + f"{'fail share':>12}")
    out = []
    for s in STATES:
        c = [len(t[s][o]) for o in OUT]
        tot = sum(c)
        fail = (c[0] + c[2] + c[3]) / tot if tot else None
        print(f"{s:>14} {tot:>5}" + "".join(f"{x:>10}" for x in c) + f"{RC.f(fail):>12}")
        out.append([s, tot] + c + [fail])
    fa = [len(t[s]["abstain"]) + len(t[s]["wrong"]) for s in STATES]
    print(f"\nabstained or wrong: {sum(fa)} in total; gold fully in context {fa[0]}, partly {fa[1]}, absent {fa[2]}")
    print("  -> 'all' = model/prompt side; 'some' and 'none' = retrieval side.  (partial answers are shown but not counted as failures here)")
    cnt = where_lost(g, rows, tr)
    tot = sum(cnt.values())
    print(f"\nwhere the {tot} missing gold chunks are (not in the top 5):")
    for k, v in cnt.items():
        print(f"  {v:>4}  {v / tot if tot else 0:>5.0%}  {k}")
    fk, nq = full_at_k(rows, tr)
    print(f"\nall gold chunks inside the first k after rerank (answerable, {nq} questions): " + ", ".join(f"k={k}: {RC.f(v)}" for k, v in fk.items()))
    pc, nq2 = pool_ceiling(rows, tr)
    print("ceiling: all gold chunks inside the top N of BM25 or dense (before fusion/rerank): " + ", ".join(f"N={k}: {RC.f(v)}" for k, v in pc.items()))
    if a.out_csv:
        with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["gold_in_top5", "n"] + OUT + ["fail_share"]); w.writerows(out)
        ids = a.out_csv.with_suffix(".ids.csv")
        with open(ids, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["id", "state", "outcome"])
            for s in STATES:
                for o in OUT:
                    w.writerows([[i, s, o] for i in t[s][o]])
        print(f"written: {a.out_csv} and {ids}")


if __name__ == "__main__":
    main()