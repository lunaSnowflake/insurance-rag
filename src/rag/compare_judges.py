#!/usr/bin/env python3
"""How much do two judges agree? Reads two judged files (the output of judge_answers.py) and compares them on the answers BOTH graded.

    python src/rag/compare_judges.py --judged-a data/eval/judge/dev_v6_k10_gptoss.jsonl --judged-b data/eval/judge/dev_v6_k10_qwen.jsonl \
        --name-a gpt-oss-120b --name-b qwen-3.8-27b --answers data/eval/answers/dev_v6_retrieved_ghelium_k10_batch10.jsonl \
        --golden data/eval/golden_set.jsonl --out-csv data/eval/judge/judges_disagree.csv

Prints, for correctness (correct / partial / wrong) and faithfulness (yes / no): the table of A against B, exact agreement, Cohen's kappa, which judge is
stricter and how often (with an exact sign test on the disagreements), plus correct-vs-not-correct as a two-way question. Then lists every disagreement with
both reasons. --out-csv writes them for reading by hand (with the question, reference and answer when --answers and --golden are given); fill `who_is_right`
with A, B, both_ok or neither. Control rows (ids starting "ctl-") are skipped. Nothing is sent to any model.

Agreement between two judges says how much a number depends on who judged it; it does not say which judge is right. For that, read the disagreements.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import comb
from pathlib import Path

ORDER = ["correct", "partial", "wrong"]       # strictest last


def load(path):
    """-> {id: record} of judge verdicts that parsed; the _meta line and control rows (ctl-...) are skipped."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if "_meta" in d or str(d.get("id", "")).startswith("ctl-") or not d.get("ok"):
                continue
            out[d["id"]] = d
    return out


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def sign_p(x, y):
    """Exact two-sided sign test p-value for x vs y disagreements, each a fair coin under 'no difference'."""
    n = x + y
    if n == 0:
        return 1.0
    k = min(x, y)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(ja, jb):
    ids = sorted(set(ja) & set(jb))
    ca, cb = [ja[i]["correct"] for i in ids], [jb[i]["correct"] for i in ids]
    fa, fb = [bool(ja[i]["faithful"]) for i in ids], [bool(jb[i]["faithful"]) for i in ids]
    n = len(ids)
    rank = {k: r for r, k in enumerate(ORDER)}
    a_strict = sum(rank[x] > rank[y] for x, y in zip(ca, cb))      # A gave a worse grade than B
    b_strict = sum(rank[y] > rank[x] for x, y in zip(ca, cb))
    na, nb = [x != "correct" for x in ca], [y != "correct" for y in cb]
    return {"ids": ids, "n": n, "ca": ca, "cb": cb, "fa": fa, "fb": fb,
            "c_agree": sum(x == y for x, y in zip(ca, cb)) / n if n else None, "c_kappa": kappa(ca, cb),
            "f_agree": sum(x == y for x, y in zip(fa, fb)) / n if n else None, "f_kappa": kappa(fa, fb),
            "bin_agree": sum(x == y for x, y in zip(na, nb)) / n if n else None, "bin_kappa": kappa(na, nb),
            "a_stricter": a_strict, "b_stricter": b_strict, "c_sign_p": sign_p(a_strict, b_strict),
            "f_a_flags": sum(not x for x in fa), "f_b_flags": sum(not y for y in fb),
            "f_only_a": sum((not x) and y for x, y in zip(fa, fb)), "f_only_b": sum(x and (not y) for x, y in zip(fa, fb))}


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judged-a", required=True, type=Path)
    ap.add_argument("--judged-b", required=True, type=Path)
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--ids", type=Path, help="compare only the ids in this file (one per line)")
    ap.add_argument("--answers", type=Path, help="answers file (adds the answer text to --out-csv)")
    ap.add_argument("--golden", type=Path, help="golden set (adds question and reference to --out-csv)")
    ap.add_argument("--out-csv", type=Path)
    a = ap.parse_args(argv)
    for p in (a.judged_a, a.judged_b):
        if not p.exists():
            raise SystemExit(f"file not found: {p}")
    ja, jb = load(a.judged_a), load(a.judged_b)
    if a.ids:
        want = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip() and not l.startswith("#")}
        ja, jb = {k: v for k, v in ja.items() if k in want}, {k: v for k, v in jb.items() if k in want}
    r = compare(ja, jb)
    na, nb = a.name_a, a.name_b
    if r["n"] == 0:
        raise SystemExit(f"no answer was graded by both ({len(ja)} in A, {len(jb)} in B); check the files and --ids")
    print(f"{r['n']} answers graded by both ({len(ja)} by {na}, {len(jb)} by {nb})\n")
    print(f"correctness: rows = {na}, columns = {nb}")
    print(f"{'':10}" + "".join(f"{k:>9}" for k in ORDER) + f"{'total':>9}")
    t = Counter(zip(r["ca"], r["cb"]))
    for x in ORDER:
        print(f"{x:10}" + "".join(f"{t[(x, y)]:>9}" for y in ORDER) + f"{sum(t[(x, y)] for y in ORDER):>9}")
    print(f"  exact agreement {fmt(r['c_agree'])}, kappa {fmt(r['c_kappa'])}")
    print(f"  {na} stricter on {r['a_stricter']}, {nb} stricter on {r['b_stricter']} (exact sign test p = {r['c_sign_p']:.4f})")
    print(f"  correct vs not-correct only: agreement {fmt(r['bin_agree'])}, kappa {fmt(r['bin_kappa'])}")
    print(f"\nfaithfulness: {na} flags {r['f_a_flags']} unfaithful, {nb} flags {r['f_b_flags']}; only {na} flags {r['f_only_a']}, only {nb} flags {r['f_only_b']}")
    print(f"  exact agreement {fmt(r['f_agree'])}, kappa {fmt(r['f_kappa'])}")
    dis = [i for i, x, y, p, q in zip(r["ids"], r["ca"], r["cb"], r["fa"], r["fb"]) if x != y or p != q]
    print(f"\n{len(dis)} answers where the judges differ on correctness or faithfulness:")
    for i in dis:
        print(f"  {i}: {na} {ja[i]['correct']}/{'faithful' if ja[i]['faithful'] else 'UNFAITHFUL'}  |  {nb} {jb[i]['correct']}/"
              f"{'faithful' if jb[i]['faithful'] else 'UNFAITHFUL'}")
        print(f"      {na}: {ja[i].get('reason', '')}")
        print(f"      {nb}: {jb[i].get('reason', '')}")
    if a.out_csv:
        ans, gold = {}, {}
        if a.answers:
            for line in open(a.answers, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    if "id" in d:
                        ans[d["id"]] = ("(abstained) " if d["parsed"].get("abstain") else "") + (d["parsed"].get("answer") or "")
        if a.golden:
            for line in open(a.golden, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    gold[d["id"]] = d
        a.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "question", "reference", "answer", f"correct_{na}", f"faithful_{na}", f"reason_{na}", f"correct_{nb}", f"faithful_{nb}",
                        f"reason_{nb}", "who_is_right", "note"])
            for i in dis:
                g = gold.get(i, {})
                w.writerow([i, g.get("question", ""), g.get("reference_answer", ""), ans.get(i, ""), ja[i]["correct"], ja[i]["faithful"],
                            ja[i].get("reason", ""), jb[i]["correct"], jb[i]["faithful"], jb[i].get("reason", ""), "", ""])
        print(f"\nwritten for reading by hand: {a.out_csv}  (fill who_is_right: {na} / {nb} / both_ok / neither)")


if __name__ == "__main__":
    main()
    