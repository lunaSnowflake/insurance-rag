#!/usr/bin/env python3
"""Risk-coverage analysis: if the system answers only when it looks confident, how much does accuracy rise and how much coverage is lost? No model calls.

    python src/rag/risk_coverage.py --golden data/eval/golden_set.jsonl --answers data/eval/answers/dev_v6_retrieved_ghelium.jsonl \
        --judged data/eval/judge/dev_retrieved_ghelium.jsonl --trace data/eval/contexts/dev_v6_trace.jsonl --out-csv data/eval/judge/risk_coverage.csv

Questions: dev answerable questions (graded by the judge when answered; an abstention is a miss) and trap questions (an answer is an error, an abstention is right).
Partly answerable questions are left out (they need the partial judge). Answers must all be judged; unjudged answers are counted and left out.
Signals (all available at answer time, none uses the gold label or the judge): the reranker's top-1 score, the mean of its top 3, the gap between its top-2, and
the number of excerpts the answer cites. The model's own abstention is the baseline. A "gate" keeps an answer only if the model answered AND the signal is in the
top share of the answered questions; the rest become abstentions. Prints, per signal: how well it separates correct from not-correct answers (AUROC with a seeded
bootstrap range), the selective-risk area (AURC, lower is better) against a random ordering and a perfect one, and a table of keep shares.
Nothing here is tuned: the keep shares are fixed (100, 90, ... 40 percent); a gate that looks useful is only a hypothesis until the test split is run once.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

KEEP = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def load_jsonl(path, key="id"):
    meta, out = {}, {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if "_meta" in d:
                meta = d["_meta"]
            elif key in d:
                out[d[key]] = d
    return meta, out


def signals(tr, parsed):
    s = (tr or {}).get("pool_scores") or []
    out = {"n_cited": float(len(parsed.get("citations") or []))}
    if s:
        out["rerank_top1"] = s[0]
        out["rerank_top3"] = sum(s[:3]) / len(s[:3])
        if len(s) > 1:
            out["rerank_gap"] = s[0] - s[1]
    return out


def build(golden, answers, judged, trace, split="dev"):
    """-> rows [{id, group, answered, outcome, sig}] and counts of what was left out."""
    rows, left = [], {"partial": 0, "unjudged": 0, "no_answer_record": 0, "other_split": 0}
    for i, g in golden.items():
        if g.get("split") != split:
            left["other_split"] += 1
            continue
        if g.get("gold_chunks") and g.get("type") == "partial":
            left["partial"] += 1
            continue
        group = "trap" if not g.get("gold_chunks") else "answerable"
        a = answers.get(i)
        if a is None or not a["parsed"].get("parse_ok"):
            left["no_answer_record"] += 1
            continue
        if a["parsed"]["abstain"]:
            rows.append({"id": i, "group": group, "answered": False, "outcome": "abstain", "sig": {}})
            continue
        if group == "trap":
            outcome = "trap_answered"
        else:
            j = judged.get(i)
            if not j or not j.get("ok"):
                left["unjudged"] += 1
                continue
            outcome = j["correct"]
        rows.append({"id": i, "group": group, "answered": True, "outcome": outcome, "sig": signals(trace.get(i), a["parsed"])})
    return rows, left


def auroc(pos, neg):
    """P(a random positive scores above a random negative); ties count half."""
    if not pos or not neg:
        return None
    gt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return gt / (len(pos) * len(neg))


def auroc_ci(pairs, seed=7, reps=1000):
    """pairs [(score, is_positive)] -> (auroc, low, high) from a seeded bootstrap over questions."""
    pos, neg = [s for s, y in pairs if y], [s for s, y in pairs if not y]
    base = auroc(pos, neg)
    if base is None:
        return None, None, None
    rng, vals = random.Random(seed), []
    for _ in range(reps):
        b = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        v = auroc([s for s, y in b if y], [s for s, y in b if not y])
        if v is not None:
            vals.append(v)
    vals.sort()
    return base, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def aurc(flags):
    """flags: 1 = answer is not correct, in the order the system trusts them (most confident first). Mean risk of the top-k over k = 1..n."""
    if not flags:
        return None
    run, tot = 0, 0.0
    for k, f in enumerate(flags, 1):
        run += f
        tot += run / k
    return tot / len(flags)


def gate_table(rows, sig, n_answerable, n_trap):
    """For each keep share: answers kept among the answered (answerable and trap together, ordered by the signal)."""
    ans = [r for r in rows if r["answered"] and sig in r["sig"]]
    ans.sort(key=lambda r: -r["sig"][sig])
    out = []
    for frac in KEEP:
        kept = ans[:round(len(ans) * frac)]
        a = [r for r in kept if r["group"] == "answerable"]
        t = [r for r in kept if r["group"] == "trap"]
        c = sum(r["outcome"] == "correct" for r in a)
        p = sum(r["outcome"] == "partial" for r in a)
        w = sum(r["outcome"] == "wrong" for r in a)
        out.append({"keep": frac, "answers": len(a), "coverage": len(a) / n_answerable if n_answerable else None,
                    "correct": c / len(a) if a else None, "correct_or_partial": (c + p) / len(a) if a else None, "wrong": w,
                    "traps_answered": len(t), "trap_abstain": 1 - len(t) / n_trap if n_trap else None})
    return out


def f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--judged", required=True, type=Path)
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out-csv", type=Path)
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("refusing the test split without --allow-test (final run only)")
    for p in (a.golden, a.answers, a.judged, a.trace):
        if not Path(p).exists():
            raise SystemExit(f"file not found: {p}")
    _, golden = load_jsonl(a.golden)
    _, answers = load_jsonl(a.answers)
    _, judged = load_jsonl(a.judged)
    _, trace = load_jsonl(a.trace)
    rows, left = build(golden, answers, judged, trace, a.split)
    n_ans = sum(r["group"] == "answerable" for r in rows)
    n_trap = sum(r["group"] == "trap" for r in rows)
    given = [r for r in rows if r["answered"] and r["group"] == "answerable"]
    cnt = lambda lab: sum(r["outcome"] == lab for r in given)  # noqa: E731
    print(f"{a.split}: {n_ans} answerable + {n_trap} trap questions used; left out: {left['partial']} partly answerable, {left['unjudged']} answered but unjudged, "
          f"{left['no_answer_record']} without a usable answer record")
    if left["unjudged"]:
        print(f"  WARNING: {left['unjudged']} answers have no judge grade; judge them first or the baseline is biased")
    print(f"\nbaseline (the model's own abstain): answers given {len(given)} of {n_ans} answerable (coverage {f(len(given) / n_ans if n_ans else None)}), "
          f"correct {cnt('correct')} partial {cnt('partial')} wrong {cnt('wrong')}; accuracy of answers given: strict {f(cnt('correct') / len(given) if given else None)}, "
          f"correct-or-partial {f((cnt('correct') + cnt('partial')) / len(given) if given else None)}; traps answered {sum(r['outcome'] == 'trap_answered' for r in rows)} of {n_trap}")
    csv_rows = []
    for sig in ("rerank_top1", "rerank_top3", "rerank_gap", "n_cited"):
        have = [r for r in given if sig in r["sig"]]
        if len(have) < 10:
            print(f"\n{sig}: only {len(have)} answered questions have it; skipped")
            continue
        s_strict = auroc_ci([(r["sig"][sig], r["outcome"] == "correct") for r in have])
        s_len = auroc_ci([(r["sig"][sig], r["outcome"] != "wrong") for r in have])
        order = sorted(have, key=lambda r: -r["sig"][sig])
        flags = [int(r["outcome"] != "correct") for r in order]
        rnd = sum(flags) / len(flags)
        orc = aurc(sorted(flags))
        print(f"\nsignal {sig}  ({len(have)} answered answerable questions)")
        print(f"  separates correct from not-correct: AUROC {f(s_strict[0])} (95% range {f(s_strict[1])}-{f(s_strict[2])});  correct-or-partial from wrong: {f(s_len[0])} ({f(s_len[1])}-{f(s_len[2])})")
        print(f"  selective risk (share not correct, averaged over coverage; lower is better): signal {f(aurc(flags))}, random order {f(rnd)}, perfect order {f(orc)}")
        print(f"  {'keep':>5} {'answers':>8} {'coverage':>9} {'correct':>8} {'corr+part':>10} {'wrong':>6} {'traps ans.':>11} {'trap abst.':>11}")
        for t in gate_table(rows, sig, n_ans, n_trap):
            print(f"  {t['keep']:>5.0%} {t['answers']:>8} {f(t['coverage']):>9} {f(t['correct']):>8} {f(t['correct_or_partial']):>10} {t['wrong']:>6} {t['traps_answered']:>11} {f(t['trap_abstain']):>11}")
            csv_rows.append([sig, t["keep"], t["answers"], t["coverage"], t["correct"], t["correct_or_partial"], t["wrong"], t["traps_answered"], t["trap_abstain"]])
    if a.out_csv and csv_rows:
        a.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["signal", "keep_share", "answers", "coverage", "correct", "correct_or_partial", "wrong", "traps_answered", "trap_abstain"])
            w.writerows(csv_rows)
        print(f"\ncurve written: {a.out_csv}")


if __name__ == "__main__":
    main()