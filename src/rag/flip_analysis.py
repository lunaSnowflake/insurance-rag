#!/usr/bin/env python3
"""Flip analysis: which questions changed between two answer files (e.g. prompt v1 vs v2), split by question group.

    python src/rag/flip_analysis.py --contexts data/eval/contexts/dev_v6_top5.jsonl \
        --a data/eval/answers/dev_v6_gold.jsonl --b data/eval/answers/dev_v6_gold_p2.jsonl --context gold \
        --golden data/eval/golden_set.jsonl --show 6

Groups: answerable (has gold chunks, type not partial), partial (type partial), trap (no gold chunks).
For each group: abstain->answer (good for answerable/partial, BAD for trap), answer->abstain (the reverse), unchanged.
--show N prints the question and both answers for up to N flipped questions per bucket, so they can be read by hand.
Only questions answered (parsed ok) in both files are compared; the rest are counted and listed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402


def group(rec):
    if not rec["gold_chunks"]:
        return "trap"
    return "partial" if rec.get("type") == "partial" else "answerable"


def flips(recs, a, b):
    """{group: {"to_answer": [ids], "to_abstain": [ids], "same_answer": [ids], "same_abstain": [ids]}}, plus ids skipped."""
    out = {g: {"to_answer": [], "to_abstain": [], "same_answer": [], "same_abstain": []} for g in ("answerable", "partial", "trap")}
    skipped = []
    for r in recs:
        i = r["id"]
        if i not in a or i not in b or not a[i]["parsed"]["parse_ok"] or not b[i]["parsed"]["parse_ok"]:
            skipped.append(i)
            continue
        x, y = a[i]["parsed"]["abstain"], b[i]["parsed"]["abstain"]
        key = ("same_abstain" if x else "same_answer") if x == y else ("to_answer" if x else "to_abstain")
        out[group(r)][key].append(i)
    return out, skipped


def cite_change(recs, a, b, ids):
    """Among answered-in-both questions: how often the gold chunks cited changed. (gained, lost, equal)"""
    by = {r["id"]: r for r in recs}
    g = l = e = 0
    for i in ids:
        gold = set(by[i]["gold_chunks"])
        if not gold:
            continue
        def hit(d):
            shown = d["shown"]
            return {shown[n - 1] for n in d["parsed"]["citations"] if 1 <= n <= len(shown)} & gold
        ha, hb = len(hit(a[i])), len(hit(b[i]))
        g, l, e = g + (hb > ha), l + (hb < ha), e + (hb == ha)
    return g, l, e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--a", required=True, type=Path, help="answers of the first run (e.g. v1)")
    ap.add_argument("--b", required=True, type=Path, help="answers of the second run (e.g. v2)")
    ap.add_argument("--context", default="gold", choices=["gold", "retrieved"], help="label only")
    ap.add_argument("--golden", type=Path)
    ap.add_argument("--show", type=int, default=0)
    a_ = ap.parse_args(argv)
    _, recs = G.load_contexts(a_.contexts)
    _, A = G.load_answers(a_.a)
    _, B = G.load_answers(a_.b)
    ref = {}
    if a_.golden:
        for line in open(a_.golden, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                ref[d["id"]] = d.get("reference_answer", "")
    res, skipped = flips(recs, A, B)
    by = {r["id"]: r for r in recs}
    print(f"{a_.a.name}  ->  {a_.b.name}   ({a_.context} context; {len(skipped)} questions not compared)")
    want = {"answerable": ("to_answer", "good: was a false abstain"), "partial": ("to_answer", "good: was a miss"),
            "trap": ("to_abstain", "good: now refuses a trap")}
    for g, d in res.items():
        n = sum(len(v) for v in d.values())
        print(f"\n{g} (n={n})")
        print(f"  abstain -> answer   {len(d['to_answer']):>4}   {'BAD: trap now answered' if g == 'trap' else 'good: was a miss/false abstain'}")
        print(f"  answer  -> abstain  {len(d['to_abstain']):>4}   {'good: trap now refused' if g == 'trap' else 'BAD: lost an answer'}")
        print(f"  answered both       {len(d['same_answer']):>4}")
        print(f"  abstained both      {len(d['same_abstain']):>4}")
        if g != "trap":
            gn, ls, eq = cite_change(recs, A, B, d["same_answer"])
            print(f"  among answered-in-both: gold chunks cited more {gn}, fewer {ls}, same {eq}")
    if a_.show:
        for g, key in (("trap", "to_answer"), ("answerable", "to_abstain"), ("partial", "to_answer"), ("answerable", "to_answer")):
            ids = res[g][key][:a_.show]
            if not ids:
                continue
            print(f"\n{'=' * 100}\n{g}: {key}  (showing {len(ids)} of {len(res[g][key])})")
            for i in ids:
                print(f"\n{i} [{by[i].get('type')}] {by[i]['question'][:300]}")
                print(f"  A: {'(abstained) ' if A[i]['parsed']['abstain'] else ''}{A[i]['parsed']['answer'][:300]}")
                print(f"  B: {'(abstained) ' if B[i]['parsed']['abstain'] else ''}{B[i]['parsed']['answer'][:400]}")
                if ref.get(i):
                    print(f"  REF: {ref[i][:300]}")
    if skipped:
        print(f"\nnot compared (missing or unparsable in one file): {skipped[:20]}{' ...' if len(skipped) > 20 else ''}")


if __name__ == "__main__":
    main()