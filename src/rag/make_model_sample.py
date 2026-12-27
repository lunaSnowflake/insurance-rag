#!/usr/bin/env python3
"""Pick a fixed, stratified sample of answerable dev questions for comparing answer models on a small free-tier budget.

    python src/rag/make_model_sample.py --contexts data/eval/contexts/dev_v6_top5.jsonl --n 60 --out data/eval/judge/model_sample_60.txt

Answerable = has gold chunks and type is not 'partial'. Questions are drawn round-robin from every (language, type) group with a fixed
seed, so the sample is spread over question kinds and is the SAME for every model compared. It is chosen without looking at any
model's answers (no picking the failures: that would make a stronger model look better by regression to the mean).
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402


def sample(recs, n, seed=11):
    groups = defaultdict(list)
    for r in recs:
        if r["gold_chunks"] and r.get("type") != "partial":
            groups[(r["language"], r["type"])].append(r["id"])
    rng = random.Random(seed)
    for k in groups:
        rng.shuffle(groups[k])
    keys, chosen = sorted(groups), []
    total = sum(len(v) for v in groups.values())
    while len(chosen) < min(n, total):
        for k in keys:
            if groups[k] and len(chosen) < n:
                chosen.append(groups[k].pop())
    return sorted(chosen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    meta, recs = G.load_contexts(a.contexts)
    if meta.get("split") == "test":
        raise SystemExit("refusing a test-split context file: the model comparison is a dev experiment")
    ids = sample(recs, a.n, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(f"# {len(ids)} answerable dev questions, seed {a.seed}, from {a.contexts.name}\n" + "\n".join(ids) + "\n",
                     encoding="utf-8")
    by = {r["id"]: r for r in recs}
    from collections import Counter
    print(f"{len(ids)} questions -> {a.out}")
    print("  by type:    ", dict(Counter(by[i]["type"] for i in ids)))
    print("  by language:", dict(Counter(by[i]["language"] for i in ids)))


if __name__ == "__main__":
    main()