#!/usr/bin/env python3
"""Show what PyMuPDF's table finder sees on one page (diagnostic; nothing is saved).

    python src/ingest/peek_tables.py data/raw/policies/niva-bupa/<file>.pdf 46
    python src/ingest/peek_tables.py <file>.pdf 54 --strategy text      # for tables drawn without ruling lines

Prints, per table: bounding box, row/column counts, and the first rows as Python lists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("page", type=int, help="1-based page number")
    ap.add_argument("--strategy", choices=["lines", "text"], default="lines",
                    help="lines: use ruling lines (default). text: infer columns from text alignment")
    ap.add_argument("--rows", type=int, default=6, help="how many rows to print per table")
    args = ap.parse_args(argv)

    import fitz  # PyMuPDF
    with fitz.open(args.pdf) as doc:
        page = doc[args.page - 1]
        if not hasattr(page, "find_tables"):
            print(f"This PyMuPDF ({fitz.VersionBind}) has no find_tables(); upgrade with: pip install -U pymupdf")
            return 1
        found = page.find_tables(strategy=args.strategy)
        print(f"page {args.page}: strategy={args.strategy}, tables found: {len(found.tables)}")
        for k, tb in enumerate(found.tables, 1):
            rows = tb.extract()
            ncols = max((len(r) for r in rows), default=0)
            x0, y0, x1, y1 = tb.bbox
            print(f"\n--- table {k}: {len(rows)} rows x {ncols} cols, bbox x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f}")
            for r in rows[: args.rows]:
                print("  ", [(c or "").replace("\n", " ")[:45] for c in r])
            if len(rows) > args.rows:
                print(f"   ... {len(rows) - args.rows} more rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())