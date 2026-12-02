#!/usr/bin/env python3
"""Layout-aware page text: separate a narrow side panel ("Simplified for you" boxes) from the main column.

Why: PDF text is stored in drawing order, not reading order. A side panel next to a clause is often drawn in
the middle of the clause's text, so plain extraction splices the panel into the sentence.

How: find a vertical white strip (no text crosses it) that splits the page into a wide main column and a
clearly narrower prose column. Lines in the narrow column are returned separately as panels.

    python src/ingest/layout.py data/raw/policies/niva-bupa/<file>.pdf 36      # inspect one page
    python src/ingest/layout.py <file>.pdf 36 --min-lines 3 --max-width 0.5     # tune thresholds

Detection is conservative: equal two-column pages, tables with a short-cell column, and full-width pages are
left untouched. Only pdf input needs PyMuPDF (imported lazily); split_page() itself is plain Python.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path


BOLD_FULL = "\ue000"      # private-use markers put in front of a line of page text to carry its typesetting
BOLD_LEAD = "\ue001"
IND_BASE = 0xE100          # chr(IND_BASE + n): the line is indented n steps (n = 1..9) from its column's left edge
INDENT_STEP = 9.0          # points


@dataclass
class Line:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    bold: int = 0            # 0 regular, 1 starts in bold (a bold term, then regular text), 2 mostly bold
    ind: int = 0             # indentation in steps from the left edge of its column (0 = flush left)

    def styled(self) -> str:
        return ({2: BOLD_FULL, 1: BOLD_LEAD}.get(self.bold, "") + (chr(IND_BASE + min(self.ind, 9)) if self.ind > 0 else "")
                + self.text)


def page_edges(lines: list["Line"], width: float, height: float) -> dict:
    """{0: left edge of the left half, 1: left edge of the right half} among this page's body lines."""
    body = [l for l in lines if 0.05 * height <= l.y0 <= 0.90 * height]
    edge = {}
    for half in (0, 1):
        xs = [l.x0 for l in body if (l.x0 >= width / 2) == bool(half)]
        if xs:
            edge[half] = min(xs)
    return edge


def doc_edges(per_page: list[dict]) -> dict:
    """One left edge per column for the whole document: a page that happens to have no flush-left line in its
    right column must not shift that column's margin."""
    out = {}
    for half in (0, 1):
        xs = [e[half] for e in per_page if half in e]
        if xs:
            out[half] = min(xs)
    return out


def assign_indents(lines: list["Line"], width: float, height: float, edges: dict | None = None) -> None:
    """Set Line.ind: how far each line starts to the right of its column's left edge (document-wide edges when
    given, otherwise this page's own)."""
    edges = edges or page_edges(lines, width, height)
    for l in lines:
        base = edges.get(1 if l.x0 >= width / 2 else 0, l.x0)
        l.ind = max(0, int(round((l.x0 - base) / INDENT_STEP)))


@dataclass
class PanelInfo:
    side: str                # "left" or "right" (where the panel sits)
    gap: tuple[float, float]
    panel_extent: tuple[float, float]
    main_extent: tuple[float, float]
    n_panel_lines: int


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


_BOLD_NAME = re.compile(r"bold|black|heavy", re.I)


def _span_bold(sp) -> bool:
    return bool(sp["flags"] & 16) or bool(_BOLD_NAME.search(sp["font"]))


def lines_from_fitz(page) -> list[Line]:
    """Lines of one PyMuPDF page in stream (drawing) order."""
    out: list[Line] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for ln in block["lines"]:
            text = _CTRL.sub("", "".join(sp["text"] for sp in ln["spans"]))   # symbol-font bullets arrive as \x07 etc.
            if text.strip():
                x0, y0, x1, y1 = ln["bbox"]
                spans = [sp for sp in ln["spans"] if sp["text"].strip()]
                n_all = sum(len(sp["text"].strip()) for sp in spans) or 1
                n_bold = sum(len(sp["text"].strip()) for sp in spans if _span_bold(sp))
                bold = 2 if n_bold >= 0.6 * n_all else (1 if n_bold and _span_bold(spans[0]) else 0)
                out.append(Line(x0, y0, x1, y1, text, bold))
    assign_indents(out, page.rect.width, page.rect.height)
    return out


_ROW_NO = re.compile(r"^\d{1,3}\.?$")


def find_panel(lines: list[Line], width: float, height: float, *, min_lines: int = 4,
               max_width_frac: float = 0.42, ratio: float = 1.4, min_gap: float = 8.0,
               min_avg_chars: float = 12.0, max_rowno_frac: float = 0.12):
    """Return (panel_line_ids, PanelInfo) or (set(), None).

    Pages where many lines are bare row numbers ("1", "24", "47.") are tables (e.g. an annexure with
    Sl. No. / Item columns), not prose with a side panel: they are left untouched."""
    body = [(i, l) for i, l in enumerate(lines) if 0.06 * height <= (l.y0 + l.y1) / 2 <= 0.94 * height]
    if len(body) < 2 * min_lines:
        return set(), None
    rowno = sum(1 for _, l in body if _ROW_NO.match(l.text.strip()))
    if rowno / len(body) > max_rowno_frac:
        return set(), None
    nbins = int(width) + 2
    cover = [0] * nbins
    for _, l in body:
        for b in range(max(0, int(l.x0)), min(nbins - 1, int(l.x1)) + 1):
            cover[b] += 1
    tol = max(1, int(0.03 * len(body)))
    lo, hi = int(0.15 * width), int(0.85 * width)

    runs, start = [], None
    for b in range(lo, hi + 1):
        if cover[b] <= tol:
            start = b if start is None else start
        elif start is not None:
            runs.append((start, b - 1))
            start = None
    if start is not None:
        runs.append((start, hi))

    best = None
    for a, b in sorted(runs, key=lambda r: r[0] - r[1]):          # widest gap first
        if b - a < min_gap:
            continue
        mid = (a + b) / 2
        left, right = [], []
        for i, l in body:
            if l.x0 < a - 1 and l.x1 > b + 1:                      # crosses the strip: full-width text, main
                continue
            (left if (l.x0 + l.x1) / 2 < mid else right).append((i, l))
        if len(left) < min_lines or len(right) < min_lines:
            continue
        ext = lambda g: (min(l.x0 for _, l in g), max(l.x1 for _, l in g))  # noqa: E731
        el, er = ext(left), ext(right)
        wl, wr = el[1] - el[0], er[1] - er[0]
        side, panel, main = ("left", left, right) if wl < wr else ("right", right, left)
        pe, me = (el, er) if side == "left" else (er, el)
        w_panel, w_main = min(wl, wr), max(wl, wr)
        avg = sum(len(l.text.strip()) for _, l in panel) / len(panel)
        if w_panel <= max_width_frac * width and w_main >= ratio * w_panel and avg >= min_avg_chars:
            best = ({i for i, _ in panel}, PanelInfo(side, (a, b), pe, me, len(panel)))
            break
    return best if best else (set(), None)


_NEW_LINE = re.compile(r"^(?:•|o\s|\d{1,2}\.\s|Note\s*:|IMPORTANT\s*:)", re.I)
_PANEL_START = re.compile(r"^simplified for you", re.I)


def group_panels(panel_lines: list[Line]) -> list[str]:
    """Order panel lines top to bottom, start a new panel at 'Simplified for you' or a large vertical gap."""
    ls = sorted(panel_lines, key=lambda l: (round(l.y0), l.x0))
    if not ls:
        return []
    heights = sorted(l.y1 - l.y0 for l in ls)
    gap_limit = max(28.0, 2.2 * heights[len(heights) // 2])
    groups: list[list[Line]] = [[]]
    for l in ls:
        prev = groups[-1][-1] if groups[-1] else None
        if prev is not None and (_PANEL_START.match(l.text.strip()) or l.y0 - prev.y1 > gap_limit):
            groups.append([])
        groups[-1].append(l)
    texts = []
    carry = ""
    for gi, g in enumerate(groups):
        out: list[str] = []
        for l in g:
            t = re.sub(r"\s+", " ", l.text).strip()
            if not out or _NEW_LINE.match(t):
                out.append(t)
            else:
                out[-1] += " " + t
        text = "\n".join(out)
        if carry:
            text, carry = carry + "\n" + text, ""
        if len(text) < 25 and gi < len(groups) - 1:      # just a column heading: attach it to the next panel
            carry = text
            continue
        texts.append(text)
    if carry:
        texts.append(carry)
    return texts


def split_page(lines: list[Line], width: float, height: float, **kw):
    """-> (main_text, [panel_text, ...], PanelInfo | None). Main text keeps the original stream order."""
    ids, info = find_panel(lines, width, height, **kw)
    main = "\n".join(l.styled() for i, l in enumerate(lines) if i not in ids)
    panels = group_panels([lines[i] for i in sorted(ids)])
    return main, panels, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("page", type=int, help="1-based page number")
    ap.add_argument("--min-lines", type=int, default=4)
    ap.add_argument("--max-width", type=float, default=0.42, help="panel width limit as fraction of page width")
    args = ap.parse_args(argv)
    import fitz  # PyMuPDF
    with fitz.open(args.pdf) as doc:
        page = doc[args.page - 1]
        W, H = page.rect.width, page.rect.height
        lines = lines_from_fitz(page)
    main_text, panels, info = split_page(lines, W, H, min_lines=args.min_lines, max_width_frac=args.max_width)
    print(f"page {args.page}: {W:.0f} x {H:.0f} pt, {len(lines)} text lines")
    if info is None:
        print("no side panel detected")
    else:
        print(f"panel on the {info.side}: x {info.panel_extent[0]:.0f}-{info.panel_extent[1]:.0f}, "
              f"main column x {info.main_extent[0]:.0f}-{info.main_extent[1]:.0f}, "
              f"gap x {info.gap[0]:.0f}-{info.gap[1]:.0f}, {info.n_panel_lines} panel lines")
    print("\n=== MAIN TEXT ===\n" + main_text)
    for k, t in enumerate(panels, 1):
        print(f"\n=== PANEL {k} ===\n{t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())