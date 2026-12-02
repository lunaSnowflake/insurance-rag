#!/usr/bin/env python3
"""Table-aware extraction: turn ruled tables (annexures, definition tables) into row-level chunks.

PyMuPDF's find_tables(strategy="lines") finds tables drawn with ruling lines. Everything here after
`from_fitz` is plain Python (testable without a PDF):

  * clean_cell      join wrapped lines, repair all-caps hyphenation ("PRO-\\nVIDED" -> "PROVIDED")
  * resolve_header  first row is the header unless it is a data row; a header is carried over to the
                    continuation of a table on the next page
  * unfold_repeated 'Sl. No. | Item | Sl. No. | Item | ...' is read as one list (1..66), not as rows of 3
  * pack_rows       rows stay whole; consecutive short rows are packed into chunks up to a token limit

Rows keep their column labels ("Definition: ...", "What Does it Mean: ...") so a chunk is understandable
on its own, which a plain-text dump of a table is not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_ROW_NO = re.compile(r"^\d{1,3}\.?$")
_SNO = re.compile(r"^(?:s\.?\s*no\.?|sl\.?\s*no\.?|sr\.?\s*no\.?|no\.?|#)$", re.I)


def est_tokens(s: str) -> int:
    return int(len(s.split()) * 1.35) + 1


@dataclass
class Table:
    page: int
    bbox: tuple[float, float, float, float]
    rows: list[list[str]]
    title: str = ""
    anchor: str = ""               # the line directly above the table (used to find the clause it belongs to)
    header: list[str] | None = None
    body: list[list[str]] = field(default_factory=list)
    continued: bool = False        # header/title carried over from the previous page


def clean_cell(cell) -> str:
    if not cell:
        return ""
    parts = [p.strip() for p in re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", str(cell)).split("\n") if p.strip()]
    out = ""
    for p in parts:
        if not out:
            out = p
        elif out.endswith("-") and out[:-1].split(" ")[-1].isupper() and p[:1].isupper():
            out = out[:-1] + p                      # PRO-/VIDED -> PROVIDED (all-caps fragments only)
        else:
            out += " " + p
    return re.sub(r"\s+", " ", out).strip()


def _numeric_like(c: str) -> bool:
    """'2%', '1000', '5,000', 'Rs 5,000': has a digit and almost no letters."""
    return any(ch.isdigit() for ch in c) and sum(ch.isalpha() for ch in c) < 3


def is_header_row(row: list[str]) -> bool:
    cells = [c for c in row if c]
    return (bool(cells) and not _ROW_NO.match(row[0] or "") and all(len(c) <= 60 for c in cells)
            and not any(_numeric_like(c) for c in cells))


_NUMBERED_CELL = re.compile(r"^\d{1,3}[.)]\s+\S")


def is_list_grid(rows: list[list[str]]) -> bool:
    """A numbered list laid out in a grid ('1. Foo | 2. Bar | 3. Baz'). It is a list, not a table:
    the running text already reads it in order, so it is not extracted as a table."""
    cells = [c for r in rows for c in r if c]
    return len(cells) >= 4 and sum(bool(_NUMBERED_CELL.match(c)) for c in cells) >= 0.7 * len(cells)


def resolve_header(rows: list[list[str]], last_header: list[str] | None):
    """-> (header | None, body_rows, continued)."""
    if not rows:
        return None, [], False
    ncols = max(len(r) for r in rows)
    if is_header_row(rows[0]):
        return rows[0], rows[1:], False
    if last_header is not None and len(last_header) == ncols:
        return last_header, rows, True
    return None, rows, False


def unfold_repeated(header: list[str] | None, rows: list[list[str]]):
    """A header made of the same block repeated k>=2 times is a multi-column list: read it as one list."""
    if not header:
        return header, rows
    n = len(header)
    for b in range(1, n // 2 + 1):
        if n % b == 0 and all(header[i] == header[i % b] for i in range(n)):
            k = n // b
            entries = []
            for j in range(k):                      # column-major: 1..22, then 23..44, ...
                for r in rows:
                    cells = (r + [""] * n)[j * b:(j + 1) * b]
                    if any(cells):
                        entries.append(cells)
            return header[:b], entries
    return header, rows


def render_row(header: list[str] | None, row: list[str]) -> str:
    if not header:
        return " | ".join(c for c in row if c)
    cells = [(h if header and i < len(header) else f"Col {i + 1}", c) for i, (h, c) in
             enumerate(zip(header or [""] * len(row), row))]
    cells = [(h or f"Col {i + 1}", c) for i, (h, c) in enumerate(cells) if c]
    if not cells:
        return ""
    if header and _SNO.match(header[0] or "") and _ROW_NO.match(row[0] or ""):
        no, rest = row[0].rstrip("."), [(h, c) for (h, c) in cells[1:]]
        if len(rest) == 1:                          # list entry: "24. ATTENDANT CHARGES"
            return f"{no}. {rest[0][1]}"
        return f"[Row {no}] " + "\n".join(f"{h}: {c}" for h, c in rest)
    return "\n".join(f"{h}: {c}" for h, c in cells)


def _sentences(text: str, limit: int) -> list[str]:
    pieces, buf = [], ""
    for sent in re.split(r"(?<=[.;])\s+(?=[A-Z(\d])", text):
        if buf and est_tokens(f"{buf} {sent}") > limit:
            pieces.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}".strip()
    pieces.append(buf)
    out = []
    for piece in pieces:
        words = piece.split()
        step = max(1, int(limit / 1.35) - 1)
        out += [" ".join(words[i:i + step]) for i in range(0, len(words), step)] if est_tokens(piece) > limit else [piece]
    return out


def pack_rows(title: str, rendered: list[str], max_tokens: int) -> list[str]:
    """Pack whole rows into chunks; a row that alone is too long is split at sentence ends and its first
    line (the row label) is repeated in each part."""
    head = (title + "\n") if title else ""
    budget = max_tokens - est_tokens(head) - 4
    chunks: list[list[str]] = [[]]
    used = 0
    for row in rendered:
        if not row:
            continue
        t = est_tokens(row)
        if t > budget:
            first = row.split("\n", 1)[0][:80]
            parts = _sentences(row, budget - est_tokens(first) - 2)
            for k, part in enumerate(parts):
                piece = part if k == 0 else f"{first} (cont.)\n{part}"
                if chunks[-1]:
                    chunks.append([])
                chunks[-1].append(piece)
                used = est_tokens(piece)
            continue
        if chunks[-1] and used + t > budget:
            chunks.append([])
            used = 0
        chunks[-1].append(row)
        used += t
    return [head + "\n".join(c) for c in chunks if c]


def merge_split_rows(rows: list[list[str]]) -> list[list[str]]:
    """A wide table cell that wraps onto a second visual row comes out as a mostly empty row whose first
    cell is blank ('' | '' | '10 Lakhs from ...' | ...). Fold such a row into the row above it.
    Deliberately narrow: >= 4 columns, blank first cell, at most a third of the cells filled, and never
    into the header row (so 2-column tables with merged first cells are untouched)."""
    out: list[list[str]] = []
    for i, r in enumerate(rows):
        filled = sum(bool(c) for c in r)
        if (i >= 2 and out and len(r) >= 4 and not r[0] and 0 < filled <= len(r) / 3
                and len(out[-1]) == len(r)):
            out[-1] = [(p + " " + c).strip() if c else p for p, c in zip(out[-1], r)]
        else:
            out.append(list(r))
    return out


_WRAP = re.compile(r"([A-Za-z]+)- ([a-z]+)")
_KEY = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731


def build_vocab(texts) -> tuple[set[str], set[str]]:
    """(words, hyphenated words) seen in running text; used to decide how a wrapped word was written."""
    words, hyph = set(), set()
    for t in texts:
        for w in re.findall(r"[A-Za-z][A-Za-z0-9+'-]*", t):
            if "-" in w.strip("-"):
                hyph.add(w.strip("-").lower())
            else:
                words.add(_KEY(w))
    return words, hyph


def repair_wraps(text: str, vocab: tuple[set[str], set[str]]) -> str:
    """'Bal- ance' -> 'Balance', 'Co- payment' -> 'Co-payment': a hyphen+space left by a wrapped cell is
    resolved by what the document itself writes elsewhere. Unknown words are left exactly as they are."""
    words, hyph = vocab

    def fix(m):
        a, b = m.group(1), m.group(2)
        if f"{a}-{b}".lower() in hyph:
            return f"{a}-{b}"
        if _KEY(a + b) in words:
            return a + b
        return m.group(0)
    return _WRAP.sub(fix, text)


_SENT_END = re.compile(r"[.!?]$")
_LABEL_LINE = re.compile(r"^[A-Z][\w+/&-]*(?: [\w+/&-]+){0,2}:\s")        # "Year 1: Once the Policy is bought."
_HEADING_LINE = re.compile(r"^\d+(?:\.\d+)+\.?\s+\S|^\d+\.\s+[A-Z]")   # "4.50. Vaccination Cover", "5. Exclusions"


_ITEM_START = re.compile(r"^(?:[a-z]{1,4}|\d{1,2})[.)]\s")
_MID_SENTENCE = re.compile(r"[a-z)]\.\s+[A-Z]")


def _body_like(text: str) -> bool:
    """Running text rather than a caption: starts with a list marker ('viii. The Cumulative...') or has a full
    stop followed by another sentence ('...form. The premium...')."""
    if _HEADING_LINE.match(text):
        return False
    if text.endswith(".") and ":" not in text and len(text.split()) <= 8:      # the tail of a paragraph: 'Policy.'
        return True
    return bool(_ITEM_START.match(text)) or bool(_MID_SENTENCE.search(text))


def title_above(lines, bbox, skip=None, max_lines: int = 4, max_chars: int = 180, max_gap: float = 26.0,
                reach: float = 120.0):
    """-> (title, anchor) for a table at `bbox`, from the lines above it (objects with x0, y0, x1, y1, text).

    anchor: the nearest line above the table, whatever it is (used to find the clause the table sits in).
    title:  contiguous lines directly above, nearest first, stopping at the first line that is body text
            (a full sentence ending in '.') or after a vertical gap. Too long -> not a title -> ''."""
    x0, y0, x1, _ = bbox
    norm = lambda t: re.sub(r"\s+", " ", t).strip()  # noqa: E731
    cand = sorted((l for l in lines if l.y1 <= y0 + 2 and l.x1 > x0 and l.x0 < x1 and norm(l.text)
                   and not (skip and skip(l.text))), key=lambda l: -l.y1)
    if not cand:
        return "", ""
    got, top = [], y0
    for l in cand:
        text = norm(l.text)
        if top - l.y1 > max_gap or l.y1 < y0 - reach:
            break
        if _body_like(text):                        # a wrapped line of running text, a list item: never a title
            break
        if got and getattr(cand[0], "bold", 0) >= 1 and getattr(l, "bold", 0) == 0:
            break                                   # a bold caption does not extend into the regular paragraph above it
        n_words = len(text.split())
        if _SENT_END.search(text) and n_words >= 6 and not (n_words <= 10 and _LABEL_LINE.match(text)):
            break                                   # body text (a short 'Label: ...' line is a title, not body)
        got.append(text)
        top = l.y0
        if len(got) >= max_lines or _HEADING_LINE.match(text):      # a title never extends above a clause heading
            break
    while got and got[-1][:1].islower():            # a title cannot begin mid-sentence: the top lines are a wrapped paragraph
        got.pop()
    title = " ".join(reversed(got))
    return (title if len(title) <= max_chars else ""), norm(cand[0].text)


def from_fitz(page, page_no: int) -> list[Table]:
    """Ruled tables with >= 2 rows and >= 2 columns (a bordered text box is 1x1 and is ignored)."""
    if not hasattr(page, "find_tables"):
        return []
    out = []
    for tb in page.find_tables(strategy="lines").tables:
        rows = [[clean_cell(c) for c in r] for r in tb.extract()]
        rows = merge_split_rows([r for r in rows if any(r)])
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2 and not is_list_grid(rows):
            out.append(Table(page_no, tuple(tb.bbox), rows))
    return out