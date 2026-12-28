#!/usr/bin/env python3
"""Paired comparison of two answer sets on the SAME questions, using the judge's grades.

    python src/rag/compare_judged.py --ids data/eval/judge/model_sample_60.txt \
        --answers-a data/eval/answers/dev_v6_gold_rerun.jsonl   --judged-a data/eval/judge/sample60_gold_lite.jsonl \
        --answers-b data/eval/answers/dev_v6_gold_ghelium.jsonl --judged-b data/eval/judge/sample60_gold_g38.jsonl

Per question the outcome is the judge's grade (correct / partial / wrong) for an answer, or 'abstained'. The table shows how each
question moved from A to B. Then two exact sign tests on the questions that changed: 'correct' (did B gain more correct answers than
it lost?) and 'wrong' (did B gain more wrong answers than it lost?). A question the judge could not grade is left out and counted.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
from judge_answers import load_judged  # noqa: E402

ORDER = ["correct", "partial", "wrong", "abstained"]


def outcome(qid, answers, judged):
    d = answers.get(qid)
    if d is None or not d["parsed"]["parse_ok"]:
        return None
    if d["parsed"]["abstain"]:
        return "abstained"
    j = judged.get(qid)
    return j["correct"] if j and j["ok"] else None


def sign_test(gain, loss):
    """Exact two-sided sign test on changed questions: p-value for gain vs loss under 'no difference' (each change a fair coin)."""
    n = gain + loss
    if n == 0:
        return 1.0
    k = min(gain, loss)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def diagnose(name, ids, answers, judged):
    """Why questions drop out on one side: counts by reason, and the judged file's own size, so a path or id mix-up is visible."""
    c = Counter()
    miss = []
    for i in ids:
        d = answers.get(i)
        if d is None:
            c["not in the answers file"] += 1
        elif not d["parsed"]["parse_ok"]:
            c["unparseable answer"] += 1
        elif d["parsed"]["abstain"]:
            c["abstained"] += 1
        elif i not in judged:
            c["answered, but no entry in the judged file"] += 1
            miss.append(i)
        elif not judged[i]["ok"]:
            c["answered, judge reply unusable"] += 1
        else:
            c["answered and graded"] += 1
    print(f"  {name}: {dict(c)}; the judged file has {len(judged)} entries" + (f"; e.g. missing {miss[:5]}" if miss else ""))


def compare(ids, ans_a, jud_a, ans_b, jud_b):
    pairs, skipped = [], []
    for i in ids:
        a, b = outcome(i, ans_a, jud_a), outcome(i, ans_b, jud_b)
        (pairs if a and b else skipped).append((i, a, b) if a and b else i)
    return pairs, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("answers-a", "judged-a", "answers-b", "judged-b"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--ids", type=Path)
    a = ap.parse_args(argv)
    for name in ("answers_a", "judged_a", "answers_b", "judged_b"):
        if not getattr(a, name).exists():
            raise SystemExit(f"file not found: {getattr(a, name)}  (--{name.replace('_', '-')})")
    _, A = G.load_answers(a.answers_a)
    _, B = G.load_answers(a.answers_b)
    _, JA = load_judged(a.judged_a)
    _, JB = load_judged(a.judged_b)
    ids = ([l.strip() for l in open(a.ids, encoding="utf-8") if l.strip() and not l.startswith("#")] if a.ids
           else sorted(set(A) & set(B)))
    pairs, skipped = compare(ids, A, JA, B, JB)
    if skipped:
        print("why questions are left out:")
        diagnose("A", ids, A, JA)
        diagnose("B", ids, B, JB)
    n = len(pairs)
    print(f"{n} questions graded or abstained in both files ({len(skipped)} left out: {skipped[:10]})")
    c = Counter((x, y) for _, x, y in pairs)
    print("\nrows = A, columns = B")
    print(f"{'':<11}" + "".join(f"{o:>11}" for o in ORDER) + f"{'total':>9}")
    for r in ORDER:
        print(f"{r:<11}" + "".join(f"{c[(r, o)]:>11}" for o in ORDER) + f"{sum(c[(r, o)] for o in ORDER):>9}")
    print(f"{'total':<11}" + "".join(f"{sum(c[(r, o)] for r in ORDER):>11}" for o in ORDER) + f"{n:>9}")
    for label in ("correct", "wrong"):
        gain = sum(1 for _, x, y in pairs if x != label and y == label)
        loss = sum(1 for _, x, y in pairs if x == label and y != label)
        print(f"\n'{label}': B has it where A did not: {gain}; A has it where B did not: {loss}; "
              f"exact sign test p = {sign_test(gain, loss):.4f}")
    moved = [(i, x, y) for i, x, y in pairs if y == "wrong" and x != "wrong"]
    if moved:
        print(f"\nquestions that are wrong in B but were not wrong in A: {[i for i, _, _ in moved]}")


if __name__ == "__main__":
    main()