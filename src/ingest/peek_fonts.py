#!/usr/bin/env python3
"""Show font size / bold / x-position of every text line on a page (diagnostic; nothing is saved).

    python src/ingest/peek_fonts.py data/raw/policies/icici-lombard/<file>.pdf 19
    python src/ingest/peek_fonts.py <file>.pdf 3 --max 60

Why: numbering alone cannot tell a heading ("15. Worldwide Cover") from a list item ("a." / "i."), because the
same markers are used for both. Headings are almost always set in a different font style (bold and/or larger).
This prints that evidence, plus a summary of which style the body text uses, so a rule can be based on it.

Columns: y position, x position, size, B = bold, font name, text.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def is_bold(span) -> bool:
    return bool(span["flags"] & 16) or bool(re.search(r"bold|black|heavy|semibold", span["font"], re.I))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("page", type=int, help="1-based page number")
    ap.add_argument("--max", type=int, default=400, help="max lines to print")
    args = ap.parse_args(argv)

    import fitz  # PyMuPDF
    with fitz.open(args.pdf) as doc:
        page = doc[args.page - 1]
        rows, style_chars = [], Counter()
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for ln in block["lines"]:
                spans = [sp for sp in ln["spans"] if sp["text"].strip()]
                if not spans:
                    continue
                text = _CTRL.sub("", "".join(sp["text"] for sp in ln["spans"])).strip()
                n_bold = sum(len(sp["text"]) for sp in spans if is_bold(sp))
                n_all = sum(len(sp["text"]) for sp in spans)
                bold = "B" if n_bold >= 0.6 * n_all else ("b" if n_bold else " ")   # b = partly bold
                size = max(sp["size"] for sp in spans)
                for sp in spans:
                    style_chars[(round(sp["size"], 1), is_bold(sp))] += len(sp["text"].strip())
                rows.append((ln["bbox"][1], ln["bbox"][0], size, bold, spans[0]["font"][:20], text))
        print(f"page {args.page}: {len(rows)} lines   (stream order; B = bold line, b = partly bold)")
        print("body style by character count:", ", ".join(
            f"{s}pt{' bold' if b else ''}: {c}" for (s, b), c in style_chars.most_common(5)))
        print(f"{'y':>6} {'x':>5} {'size':>5}  B  {'font':<20} text")
        for y, x, size, bold, font, text in rows[: args.max]:
            print(f"{y:6.0f} {x:5.0f} {size:5.1f}  {bold}  {font:<20} {text[:95]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())