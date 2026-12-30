#!/usr/bin/env python3
"""A side-by-side reading sheet: the same questions answered one per call (A) and in a batch (B), with the reference, to read and compare by hand.

    python src/rag/make_ab_sheet.py --contexts data/eval/contexts/dev_v6_top5.jsonl --golden data/eval/golden_set.jsonl \
        --a data/eval/answers/dev_v6_retrieved_ghelium.jsonl --b data/eval/answers/dev_v6_retrieved_ghelium_batch10_all.jsonl \
        --n 50 --out data/eval/judge/ab_sheet.csv

Questions are drawn at random (--seed) in proportion to the three groups (answerable, partly answerable, trap), only from questions both files answered or
abstained on. --only-differences draws only from questions where A and B made a different answer-or-abstain decision. --judged-a / --judged-b add the
answer judge's grade as a column (the judge is a hint, not the truth). --blind hides which side is which: columns become answer_1 / answer_2 in a random order per
question and a separate *_key.csv says which is A; read first, open the key after. Fill `human_pick` with 1/2 (or A/B), `same`, or `both_bad`, and `note`.
--ids / --groups restrict the draw; --ids-out writes the chosen ids so the judge can be run on exactly them. Nothing is sent to any model.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
from flip_analysis import group  # noqa: E402
from judge_answers import load_judged  # noqa: E402


def text(d):
    p = d["parsed"]
    return ("(abstained) " if p["abstain"] else "") + (p.get("answer") or "")


def pick_ids(recs, A, B, n, seed, only_diff=False, allowed=None, groups=None):
    """-> list of ids: stratified by group, proportional to group size, at least one per non-empty group, sorted by id."""
    ok = [r for r in recs if r["id"] in A and r["id"] in B and A[r["id"]]["parsed"]["parse_ok"] and B[r["id"]]["parsed"]["parse_ok"]]
    if allowed is not None:
        ok = [r for r in ok if r["id"] in allowed]
    if groups:
        ok = [r for r in ok if group(r) in groups]
    if only_diff:
        ok = [r for r in ok if A[r["id"]]["parsed"]["abstain"] != B[r["id"]]["parsed"]["abstain"]]
    by = defaultdict(list)
    for r in ok:
        by[group(r)].append(r["id"])
    n = min(n, len(ok))
    rng = random.Random(seed)
    quota = {g: max(1, round(n * len(v) / len(ok))) for g, v in by.items()} if ok else {}
    while sum(quota.values()) > n:                      # rounding can overshoot: trim the largest group
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        g = max(by, key=lambda k: len(by[k]) - quota[k])
        quota[g] += 1
    out = []
    for g, v in sorted(by.items()):
        out += rng.sample(sorted(v), min(quota[g], len(v)))
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--a", required=True, type=Path, help="answers of A (one question per call)")
    ap.add_argument("--b", required=True, type=Path, help="answers of B (batch run)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only-differences", action="store_true")
    ap.add_argument("--judged-a", type=Path)
    ap.add_argument("--judged-b", type=Path)
    ap.add_argument("--ids", type=Path, help="draw only from the ids in this file (one per line); with the 60-sample both runs are already judged")
    ap.add_argument("--groups", default=None, help="comma list of answerable,partial,trap to draw from (the answer judge is meant for answerable)")
    ap.add_argument("--ids-out", type=Path, help="also write the chosen ids here, for judge_answers.py --ids")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    _, recs = G.load_contexts(a.contexts)
    _, A = G.load_answers(a.a)
    _, B = G.load_answers(a.b)
    by = {r["id"]: r for r in recs}
    ref = {}
    for line in open(a.golden, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            ref[d["id"]] = d.get("reference_answer", "")
    ja = load_judged(a.judged_a)[1] if a.judged_a else {}
    jb = load_judged(a.judged_b)[1] if a.judged_b else {}
    allowed = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip() and not l.startswith("#")} if a.ids else None
    ids = pick_ids(recs, A, B, a.n, a.seed, a.only_differences, allowed, set(a.groups.split(",")) if a.groups else None)
    if a.ids_out:
        a.ids_out.write_text("\n".join(ids) + "\n", encoding="utf-8")
    grade = lambda j, i, d: ("abstained" if d["parsed"]["abstain"] else (j[i]["correct"] if i in j and j[i].get("ok") else ""))  # noqa: E731
    rng = random.Random(a.seed + 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    key = []
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["id", "group", "type", "language", "question", "reference"]
        if a.blind:
            head += ["answer_1", "answer_2"]
        else:
            head += ["answer_A", "answer_B"]
        if a.judged_a or a.judged_b:
            head += ["judge_1", "judge_2"] if a.blind else ["judge_A", "judge_B"]
        w.writerow(head + ["human_pick", "note"])
        for i in ids:
            r = by[i]
            xa, xb = (text(A[i]), grade(ja, i, A[i])), (text(B[i]), grade(jb, i, B[i]))
            swap = a.blind and rng.random() < 0.5
            first, second = (xb, xa) if swap else (xa, xb)
            key.append([i, "B" if swap else "A", "A" if swap else "B"])
            row = [i, group(r), r.get("type", ""), r.get("language", ""), r["question"], ref.get(i, ""), first[0], second[0]]
            if a.judged_a or a.judged_b:
                row += [first[1], second[1]]
            w.writerow(row + ["", ""])
    if a.blind:
        kp = a.out.with_name(a.out.stem + "_key.csv")
        with open(kp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer_1_is", "answer_2_is"])
            w.writerows(key)
        print(f"key (open after reading): {kp}")
    from collections import Counter
    print(f"{len(ids)} questions -> {a.out}   groups: {dict(Counter(group(by[i]) for i in ids))}")


if __name__ == "__main__":
    main()