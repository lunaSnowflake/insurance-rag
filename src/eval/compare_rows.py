#!/usr/bin/env python3
"""Put error bars on the ablation table, and compare two rows question by question.

Input: files written by  retrieval_eval.py --per-question FILE  (one JSON line per row x question).

    # 1. every row with a 95% confidence interval
    python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl

    # 2. is each row really better than a baseline? (paired, same questions)
    python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl \
        --baseline "clause(ctx)+hybrid"

    # 3. chosen pairs, optionally across two runs (ctx vs text); name a row as  FILESTEM:ROW  if labels collide
    python src/eval/compare_rows.py --perq results/perq_ctx.jsonl results/perq_text.jsonl \
        --pairs "perq_ctx:clause(ctx)+hybrid+rerank20" "perq_text:clause+hybrid+rerank20"

    # every "+rw" row against its own base row (query-rewrite experiment)
    python src/eval/compare_rows.py --perq results/perq_dev_v6_rw.jsonl --vs-base +rw +rw+orig

    # restrict to a slice of the questions
    python src/eval/compare_rows.py --perq ... --baseline ROW --where language=hinglish

Two ideas:
  * Bootstrap interval: redraw the questions with replacement many times, recompute the score each time; the middle
    95% of those scores is the interval. It says how much the score would move with a different set of questions of
    the same kind. Wider with fewer questions.
  * Paired comparison: both rows answered the SAME questions, so look at the per-question difference. Questions where
    both rows succeed (or both fail) say nothing about which row is better; only the questions where they differ do.
    That is far more sensitive than comparing two separate intervals.
Pure numpy; no models.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

METRICS = ("hit@1", "hit@3", "hit@5", "hit@10", "recall@5", "full@5", "full@10", "mrr")
BINARY = {"hit@1", "hit@3", "hit@5", "hit@10", "full@5", "full@10"}   # each question scores 0 or 1
DEFAULT_SHOW = ("hit@1", "hit@5", "full@5", "mrr")


def load(paths):
    """{key: {question_id: record}} where key is 'stem:row'. Also returns a map from bare row label to keys."""
    data, bare = {}, {}
    for p in paths:
        stem = Path(p).stem
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = f"{stem}:{r['row']}"
                data.setdefault(key, {})[r["id"]] = r
                bare.setdefault(r["row"], set()).add(key)
    return data, bare


def resolve(name, data, bare):
    if name in data:
        return name
    keys = bare.get(name, set())
    if len(keys) == 1:
        return next(iter(keys))
    if len(keys) > 1:
        raise SystemExit(f"row '{name}' exists in several files; write it as FILESTEM:ROW, one of: {sorted(keys)}")
    raise SystemExit(f"unknown row '{name}'. Known rows: {sorted(bare)}")


def where_filter(rows, conds):
    for c in conds or []:
        k, _, v = c.partition("=")
        rows = {i: r for i, r in rows.items() if str(r.get(k)) == v}
    return rows


def boot_idx(n, B, seed):
    """Bootstrap sample indices, shared by every comparison so results are reproducible."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def interval(values, idx, alpha=0.05):
    """Mean and percentile bootstrap interval of a per-question 0/1 (or 0..1) score array."""
    v = np.asarray(values, dtype=float)
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def sign_test_p(a_only, b_only):
    """Exact two-sided sign test on the questions where exactly one row succeeded (ties carry no information)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(a_vals, b_vals, idx, metric, alpha=0.05):
    """Difference A - B with bootstrap interval; for 0/1 metrics also who won on how many questions + sign test."""
    a, b = np.asarray(a_vals, float), np.asarray(b_vals, float)
    d = a - b
    mean, lo, hi = interval(d, idx, alpha)
    out = dict(diff=mean, lo=lo, hi=hi, verdict="unclear")
    if lo > 0:
        out["verdict"] = "A better"
    elif hi < 0:
        out["verdict"] = "B better"
    if metric in BINARY:
        out["a_only"] = int(((a == 1) & (b == 0)).sum())
        out["b_only"] = int(((a == 0) & (b == 1)).sum())
        out["p"] = sign_test_p(out["a_only"], out["b_only"])
    return out


def aligned(data, ka, kb, conds):
    ra, rb = where_filter(data[ka], conds), where_filter(data[kb], conds)
    if set(ra) != set(rb):
        only_a, only_b = sorted(set(ra) - set(rb)), sorted(set(rb) - set(ra))
        raise SystemExit(f"rows cover different questions (only in {ka}: {only_a[:5]}, only in {kb}: {only_b[:5]}); "
                         "a paired comparison needs the same questions in both. Re-run with the same --split/--verified-only.")
    ids = sorted(ra)
    return ids, ra, rb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perq", nargs="+", required=True, help="per-question files from retrieval_eval.py --per-question")
    ap.add_argument("--baseline", help="compare every other row against this row (paired)")
    ap.add_argument("--pairs", nargs="+", metavar="ROW", help="ROW_A ROW_B [ROW_A ROW_B ...]: A minus B")
    ap.add_argument("--vs-base", nargs="+", metavar="SUFFIX",
                    help="for every row ending in SUFFIX (e.g. +rw  +rw+orig) compare it with the same row without the suffix")
    ap.add_argument("--metrics", nargs="+", default=list(DEFAULT_SHOW), choices=METRICS)
    ap.add_argument("--where", nargs="+", help="keep only questions with KEY=VALUE (type, language, author, ngold)")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    data, bare = load(a.perq)
    if not data:
        raise SystemExit("no records found")
    def show(key):
        row = key.split(":", 1)[1]
        return row if len(bare[row]) == 1 else key        # add the file name only when two files share a row label

    keys = sorted(data, key=show)
    LW = max(len(show(k)) for k in keys) + 2

    # ---- 1. every row with an interval
    print(f"95% bootstrap intervals ({a.resamples} resamples of the questions)"
          + (f", only {' '.join(a.where)}" if a.where else "") + "\n")
    print(f"{'row':<{LW}}{'n':>4}  " + "   ".join(f"{m:<20}" for m in a.metrics))
    for key in keys:
        name = show(key)
        rows = where_filter(data[key], a.where)
        if not rows:
            continue
        ids = sorted(rows)
        idx = boot_idx(len(ids), a.resamples, a.seed)
        cells = []
        for m in a.metrics:
            mean, lo, hi = interval([rows[i][m] for i in ids], idx)
            cells.append(f"{mean:.2f} [{lo:.2f}-{hi:.2f}]".ljust(20))
        print(f"{name:<{LW}}{len(ids):>4}  " + "   ".join(cells))

    # ---- 2. paired comparisons
    pairs = []
    if a.baseline:
        base = resolve(a.baseline, data, bare)
        pairs += [(k, base) for k in sorted(data) if k != base]
    for suf in a.vs_base or []:
        for k in sorted(data):
            stem, row = k.split(":", 1)
            if row.endswith(suf):
                base = f"{stem}:{row[:-len(suf)]}"
                if base not in data:
                    raise SystemExit(f"row '{row}' has no base row '{row[:-len(suf)]}' in {stem}")
                pairs.append((k, base))
    if a.pairs:
        if len(a.pairs) % 2:
            raise SystemExit("--pairs needs an even number of rows (A B A B ...)")
        pairs += [(resolve(a.pairs[i], data, bare), resolve(a.pairs[i + 1], data, bare)) for i in range(0, len(a.pairs), 2)]
    if pairs:
        print("\nPaired comparison, A minus B on the same questions "
              "(+ = A better). 'A-only/B-only' = questions only that row got right.\n")
        for ka, kb in pairs:
            ids, ra, rb = aligned(data, ka, kb, a.where)
            idx = boot_idx(len(ids), a.resamples, a.seed)
            print(f"A = {ka.split(':', 1)[1]}\nB = {kb.split(':', 1)[1]}   (n={len(ids)})")
            for m in a.metrics:
                r = paired([ra[i][m] for i in ids], [rb[i][m] for i in ids], idx, m)
                extra = f"   A-only {r['a_only']:>2}  B-only {r['b_only']:>2}  sign-test p={r['p']:.3f}" if m in BINARY else ""
                print(f"  {m:<9} diff {r['diff']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  -> {r['verdict']:<9}{extra}")
            print()
        print("Reading: 'A better' / 'B better' only if the interval of the difference excludes 0. Each pair and\n"
              "metric is a separate test; with many comparisons a few will look significant by chance, so treat\n"
              "isolated wins as leads, not findings, and check them in the per-question files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())