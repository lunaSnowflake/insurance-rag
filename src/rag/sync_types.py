#!/usr/bin/env python3
"""Copy the question `type` from the golden .jsonl into an existing contexts file, without re-running retrieval.

    python src/rag/sync_types.py --contexts data/eval/contexts/dev_v6_top5.jsonl --golden data/eval/golden_set.jsonl

Use it after a label-only change to the golden set (a type was changed, nothing else). It refuses if gold_chunks or the
question differ for any id, because then the saved contexts really are stale and retrieval must be re-run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def sync(contexts: Path, golden: Path):
    gold = {}
    for line in golden.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            gold[d["id"]] = d
    lines, changed, stale = [], [], []
    for line in contexts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "_meta" not in d:
            g = gold.get(d["id"])
            if g is None:
                stale.append(d["id"])
            elif g["gold_chunks"] != d["gold_chunks"] or g["question"] != d["question"]:
                stale.append(d["id"])
            elif g["type"] != d["type"]:
                changed.append((d["id"], d["type"], g["type"]))
                d["type"] = g["type"]
        lines.append(json.dumps(d, ensure_ascii=False))
    if stale:
        raise SystemExit(f"{len(stale)} questions differ in gold_chunks/question or are missing from the golden set (e.g. {stale[:5]}); re-run build_contexts.py")
    contexts.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    a = ap.parse_args(argv)
    changed = sync(a.contexts, a.golden)
    print(f"{len(changed)} types updated: {changed}")


if __name__ == "__main__":
    sys.exit(main())