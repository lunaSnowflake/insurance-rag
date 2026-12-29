#!/usr/bin/env python3
"""Choose what to judge and what to read by hand after a prompt change (v1 -> v2), from the flip analysis.

    python src/rag/make_flip_sample.py --contexts data/eval/contexts/dev_v6_top5.jsonl \
        --a data/eval/answers/dev_v6_retrieved.jsonl --b data/eval/answers/dev_v6_retrieved_p2.jsonl \
        --out-ids data/eval/judge/flip_ids.txt --out-partial data/eval/judge/partial_to_read.csv

Writes (1) --out-ids: ids for `judge_answers.py --ids`, judged on the B answers: every answerable question that went abstain->answer
(the new answers), plus --n-base answerable questions answered in BOTH runs, drawn at random with --seed (the baseline: how often the
answers we already had are correct). Partly answerable questions are NOT sent to the judge (it is not partial-aware yet).
(3) --out-trap (optional): trap questions that A abstained on and B answered, to read by hand. Fill `human_verdict`:
names_gap_ok (says the wording does not cover it; anything extra is true and relevant), answers_as_if_covered (treats the trap as
answerable), or false_extra (says it is not covered but adds a wrong statement).
(2) --out-partial: a CSV of the partly answerable questions that A and B both answered or only B answered, with both answers and the
reference, for you to read; fill `human_verdict` with good / gap_not_named / wrong.
Prints how many of the new answers had the gold chunk in the context (an abstain there was the right behaviour).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
from flip_analysis import flips  # noqa: E402


def choose(recs, A, B, n_base=25, seed=7):
    res, _ = flips(recs, A, B)
    new = sorted(res["answerable"]["to_answer"])
    base = sorted(res["answerable"]["same_answer"])
    rng = random.Random(seed)
    base = sorted(rng.sample(base, min(n_base, len(base))))
    partial = sorted(res["partial"]["to_answer"] + res["partial"]["same_answer"])
    return new, base, partial


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--golden", type=Path, help="adds the reference answer to the partial and trap CSVs")
    ap.add_argument("--n-base", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-ids", required=True, type=Path)
    ap.add_argument("--out-partial", required=True, type=Path)
    ap.add_argument("--out-trap", type=Path, help="CSV of trap questions that A abstained on and B answered, to read by hand")
    a = ap.parse_args(argv)
    _, recs = G.load_contexts(a.contexts)
    _, A = G.load_answers(a.a)
    _, B = G.load_answers(a.b)
    by = {r["id"]: r for r in recs}
    new, base, partial = choose(recs, A, B, a.n_base, a.seed)
    shown = lambda i: set(B[i]["shown"]) & set(by[i]["gold_chunks"])  # noqa: E731
    in_ctx = [i for i in new if shown(i)]
    a.out_ids.parent.mkdir(parents=True, exist_ok=True)
    a.out_ids.write_text("# new answers (abstain -> answer), then baseline answered in both\n"
                         + "\n".join(new + base) + "\n", encoding="utf-8")
    ref = {}
    if not a.golden:
        print("note: no --golden given, so the reference column in the CSVs is empty (add --golden data/eval/golden_set.jsonl to fill it)")
    if a.golden:
        for line in open(a.golden, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                ref[d["id"]] = d.get("reference_answer", "")
    with open(a.out_partial, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "answer_A", "answer_B", "reference", "human_verdict"])
        for i in partial:
            w.writerow([i, by[i]["question"], A[i]["parsed"]["answer"], B[i]["parsed"]["answer"], ref.get(i, ""), ""])
    if a.out_trap:
        res, _ = flips(recs, A, B)
        with open(a.out_trap, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "question", "answer_A", "answer_B", "reference", "human_verdict"])
            for i in sorted(res["trap"]["to_answer"]):
                w.writerow([i, by[i]["question"], A[i]["parsed"]["answer"], B[i]["parsed"]["answer"], ref.get(i, ""), ""])
        print(f"trap questions B answered and A did not: {len(res['trap']['to_answer'])} -> {a.out_trap}")
    print(f"judge list: {len(new)} new answers + {len(base)} baseline = {len(new) + len(base)} -> {a.out_ids}")
    print(f"  of the {len(new)} new answers, gold chunk in context for {len(in_ctx)}; NOT in context for {len(new) - len(in_ctx)}")
    print(f"to read by hand: {len(partial)} partly answerable questions -> {a.out_partial}")


if __name__ == "__main__":
    main()