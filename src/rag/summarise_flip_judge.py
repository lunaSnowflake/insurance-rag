#!/usr/bin/env python3
"""Split the judge's verdicts on a flip sample into the groups that answer 'are v2's new answers right?'.

    python src/rag/summarise_flip_judge.py --judged data/eval/judge/dev_v6_retrieved_p2_flips.jsonl \
        --ids data/eval/judge/flip_ids.txt --contexts data/eval/contexts/dev_v6_top5.jsonl \
        --answers data/eval/answers/dev_v6_retrieved_p2.jsonl --old-answers data/eval/answers/dev_v6_retrieved.jsonl

Groups: NEW = abstained under v1, answered under v2 (split: gold chunk in the context / not in the context); BASELINE = answered by both.
Per group: correct / partial / wrong and faithful, with 95% ranges. Lists the wrong ones so they can be read.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
from judge_answers import load_judged, wilson  # noqa: E402


def groups(recs, new_answers, old_answers, judged_ids):
    by = {r["id"]: r for r in recs}
    g = {"NEW, gold chunk in context": [], "NEW, gold chunk NOT in context": [], "BASELINE (answered by both)": []}
    for i in judged_ids:
        if i not in by or i not in new_answers or i not in old_answers:
            continue
        was_abstain = old_answers[i]["parsed"]["abstain"]
        if was_abstain:
            in_ctx = bool(set(new_answers[i]["shown"]) & set(by[i]["gold_chunks"]))
            g["NEW, gold chunk in context" if in_ctx else "NEW, gold chunk NOT in context"].append(i)
        else:
            g["BASELINE (answered by both)"].append(i)
    return g


def tally(ids, judged):
    ok = [judged[i] for i in ids if i in judged and judged[i]["ok"]]
    c = Counter(d["correct"] for d in ok)
    return {"n": len(ok), "correct": c["correct"], "partial": c["partial"], "wrong": c["wrong"],
            "faithful": sum(d["faithful"] for d in ok)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judged", required=True, type=Path)
    ap.add_argument("--ids", required=True, type=Path)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--answers", required=True, type=Path, help="the NEW answers (v2) that were judged")
    ap.add_argument("--old-answers", required=True, type=Path, help="the v1 answers of the same context")
    a = ap.parse_args(argv)
    _, recs = G.load_contexts(a.contexts)
    _, new = G.load_answers(a.answers)
    _, old = G.load_answers(a.old_answers)
    _, judged = load_judged(a.judged)
    ids = [l.strip() for l in open(a.ids, encoding="utf-8") if l.strip() and not l.startswith("#")]
    for name, g in groups(recs, new, old, ids).items():
        t = tally(g, judged)
        if not t["n"]:
            print(f"\n{name}: none")
            continue
        n = t["n"]
        lo, hi = wilson(t["correct"], n)
        wl, wh = wilson(t["wrong"], n)
        print(f"\n{name}  (n={n})")
        print(f"  correct {t['correct']} = {t['correct'] / n:.2f}  (95% range {lo:.2f}-{hi:.2f})   partial {t['partial']}   "
              f"wrong {t['wrong']} = {t['wrong'] / n:.2f}  (95% range {wl:.2f}-{wh:.2f})   faithful {t['faithful']}/{n}")
        bad = [i for i in g if i in judged and judged[i]["ok"] and judged[i]["correct"] == "wrong"]
        if bad:
            print(f"  wrong: {bad}")


if __name__ == "__main__":
    main()