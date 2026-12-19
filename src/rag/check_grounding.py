#!/usr/bin/env python3
"""Run the number-grounding check (grounding.py) over saved answers and report which answers state a number the text does not.

    python src/rag/check_grounding.py --answers data/eval/answers/dev_v1_retrieved.jsonl --contexts data/eval/contexts/dev_top5.jsonl \
        --golden data/eval/golden_set.jsonl --judge data/eval/judge/dev_v1_retrieved_all.jsonl

--against cited (default): numbers must appear in the excerpts the answer cites, the same standard as the judge's "faithful".
--against shown: numbers may appear in any of the excerpts the model was shown (looser).
--judge FILE (optional): cross-tab the flags against the judge's grades, to see what the check adds and where it is wrong.
Only answers to answerable questions that were actually answered are checked (abstentions state no figures).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
import grounding as GR  # noqa: E402
from judge_answers import load_judged  # noqa: E402
from make_label_sheet import judgeable  # noqa: E402


def check(contexts, answers, golden, against="cited"):
    items = judgeable(contexts, answers, golden)
    _, recs = G.load_contexts(contexts)
    _, done = G.load_answers(answers)
    by_id = {r["id"]: r for r in recs}
    names = {v for r in recs for c in r["retrieved"] + r["gold_context"] for v in (c.get("plan"), c.get("insurer")) if v}
    out = []
    for it in items:
        if against == "shown":
            pool = {c["chunk_id"]: c for c in by_id[it["id"]]["retrieved"] + by_id[it["id"]]["gold_context"]}
            texts = [pool[i]["text"] for i in done[it["id"]]["shown"] if i in pool]
        else:
            texts = [c["text"] for c in it["cited"]]
        out.append({**it, "flagged": GR.ungrounded(it["answer"], texts, it["question"], ignore=names)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--judge", type=Path)
    ap.add_argument("--against", default="cited", choices=["cited", "shown"])
    a = ap.parse_args(argv)
    rows = check(a.contexts, a.answers, a.golden, a.against)
    flagged = [r for r in rows if r["flagged"]]
    print(f"number-grounding ({a.against} excerpts): {len(flagged)} of {len(rows)} answers state a number not found in the text")
    for r in flagged:
        print(f"  {r['id']}: {r['flagged']}\n      {r['answer'][:220]}")
    if a.judge:
        _, j = load_judged(a.judge)
        usable = [r for r in rows if r["id"] in j and j[r["id"]]["ok"]]
        bad_j = lambda r: (not j[r["id"]]["faithful"])           # noqa: E731
        both = [r["id"] for r in usable if r["flagged"] and bad_j(r)]
        only_check = [r["id"] for r in usable if r["flagged"] and not bad_j(r)]
        only_judge = [r["id"] for r in usable if not r["flagged"] and bad_j(r)]
        print(f"\nagainst the judge's 'faithful' grade ({len(usable)} answers judged):")
        print(f"  flagged by both            {len(both)}  {both}")
        print(f"  flagged by the check only  {len(only_check)}  {only_check}   (false alarm, or a figure the judge missed)")
        print(f"  flagged by the judge only  {len(only_judge)}  {only_judge}   (the check cannot see these: no wrong number)")


if __name__ == "__main__":
    main()