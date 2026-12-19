#!/usr/bin/env python3
"""Turn the golden-set CSV into the .jsonl the scripts read, and record exactly which file the numbers refer to.

    python src/eval/freeze_golden.py --csv data/eval/golden_set.csv --out data/eval/golden_set.jsonl

Writes <out> and <out>.meta.json (sha256 of the CSV, row counts by split / type / author). Rows with
chunk_label_confidence=pending are dropped (that column is optional). gold_chunks becomes a list;
verified_by_human becomes a bool. Quote the sha256 next to any result so a number can be tied to one version of the set.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED = ["id", "split", "question", "language", "type", "difficulty", "insurer", "gold_chunks", "reference_answer", "author"]


def convert(csv_path: Path):
    raw = csv_path.read_bytes()
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    missing = [c for c in REQUIRED if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    out = []
    for r in rows:
        if r.get("chunk_label_confidence") == "pending":
            continue
        d = dict(r)
        d["gold_chunks"] = [x.strip() for x in (r["gold_chunks"] or "").split(";") if x.strip()]
        d["verified_by_human"] = str(r.get("verified_by_human", "")).strip().lower() == "true"
        out.append(d)
    return out, hashlib.sha256(raw).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    rows, sha = convert(a.csv)
    ids = Counter(r["id"] for r in rows)
    dup = [i for i, n in ids.items() if n > 1]
    if dup:
        raise SystemExit(f"duplicate ids: {dup}")
    a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    meta = {"csv": str(a.csv), "sha256": sha, "rows": len(rows),
            "by_split": Counter(r["split"] for r in rows), "by_type": Counter(r["type"] for r in rows),
            "by_author": Counter(r["author"] for r in rows), "verified": Counter(r["verified_by_human"] for r in rows)}
    Path(str(a.out) + ".meta.json").write_text(json.dumps(meta, indent=2, default=dict), encoding="utf-8")
    print(f"{len(rows)} rows -> {a.out}\nsha256 {sha}")
    for k in ("by_split", "by_type", "by_author"):
        print(f"  {k}: {dict(meta[k])}")


if __name__ == "__main__":
    sys.exit(main())