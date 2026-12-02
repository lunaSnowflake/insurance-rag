#!/usr/bin/env python3
"""Split a numbered policy wording (PDF or text dump) into clause-level chunks with metadata.

    python src/ingest/clause_splitter.py data/raw/policies/niva-bupa/<file>.pdf --doc-id nb-reassure30-pw
    python src/ingest/clause_splitter.py <file>.pdf --doc-id nb-reassure30-pw --show 5.1.2
    python src/ingest/clause_splitter.py excerpt.txt --doc-id nb-reassure30-pw --partial   # text, pages split by \\f

What it does
  * strips running headers/footers (auto-detected, plus a Niva Bupa 'Product Name: ... UIN:' pattern)
  * joins marker-only lines ("5.1.2." / "a." on one line, text on the next)
  * finds numbered headings (2.1.33, 5.1.2, 4.55 ...) and ACCEPTS one only if it follows the numbering
    sequence, so a wrapped line like "6 months of cover" is never mistaken for section 6
  * keeps lettered / roman sub-items (a. b. i. ii.) inside their parent clause, as clean "(a) ..." lines
  * one chunk per numbered clause; clauses longer than --max-tokens are split at item boundaries and
    each part restates the clause heading (and the parent list item for roman sub-items)
  * records section_path, page range, and the IRDAI exclusion code (Excl01, Excl02 ...) when present
  * writes data/processed/<doc_id>.chunks.jsonl; `embed_text` = breadcrumb + text (what you embed)

Standard library only (PyMuPDF is imported lazily, only for .pdf input).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout  # noqa: E402  (stdlib only at import time; PyMuPDF is imported lazily)

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- patterns
HEAD_MULTI = re.compile(r"^(?P<num>\d+(?:\.\d+)+)\.?\s+(?P<title>\S.*)$")  # 2.1.33.  /  5.1  /  4.55.
HEAD_TOP = re.compile(r"^(?P<num>\d+)\.\s+(?P<title>\S.*)$")                # "5. Exclusions" (dot required)
TITLE_START = re.compile(r"^[A-Z(\"'“‘]")  # a real title starts like a title, not like "lakh of cover"
MARKER_ALONE = re.compile(r"^(?:\d+(?:\.\d+)+\.?|\d+\.|[a-z]\.|[ivx]{2,5}\.)$")
ITEM = re.compile(r"^(?P<m>\d{1,2}|[a-z]|[ivx]{2,5})\.\s+(?P<t>\S.*)$")
NOTE = re.compile(r"^(?:Note|Notes|Illustration|Explanation|Example)s?\s*[:.\-]", re.I)
EXCL_CODE = re.compile(r"\bCode\s*[-–—:]?\s*(Excl\s?\d{1,2})\b", re.I)
UIN_IN_TEXT = re.compile(r"UIN:\s*([A-Z]{5,8}\d{4,6}V\d{6})")
# "4.12. e-Consultation", "5.1.3. 30-day waiting period": a multi-level number WITH a trailing dot is a heading
# whatever the title starts with. The numbering-sequence check is what protects against false positives.
DOTTED_HEAD = re.compile(r"^\d+(?:\.\d+)+\.\s+\S")
DEFAULT_BOILERPLATE = [re.compile(r"^Product Name:.*UIN:")]
ROMANS = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
          "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx"]


# ---------------------------------------------------------------- helpers
# This PDF font puts a lowercase 'l' where a capital 'I' belongs: "ln case", "lnsured", "lf the", "lndia".
# Only word-initial 'ln...' and the whole word 'lf' are touched, so "online", "self", URL paths and e-mails are safe.
OCR_L = re.compile(r"(?<![\w/.@:-])l(?=n|f\b)")


class Ln(str):
    """A line of text that remembers how it was typeset. bold: 0 regular, 1 starts in bold (a bold term, then
    regular text), 2 mostly bold. mb: the list marker at the start of the line is bold."""
    bold: int = 0
    mb: bool = False
    ind: int = 0            # indentation steps from the column's left edge

    def __new__(cls, s: str, bold: int = 0, mb: bool = False, ind: int = 0):
        o = super().__new__(cls, s)
        o.bold, o.mb, o.ind = bold, mb, ind
        return o


def parse_line(s: str) -> Ln:
    bold = {layout.BOLD_FULL: 2, layout.BOLD_LEAD: 1}.get(s[:1], 0)
    if bold:
        s = s[1:]
    ind = 0
    if s and layout.IND_BASE < ord(s[0]) <= layout.IND_BASE + 9:
        ind, s = ord(s[0]) - layout.IND_BASE, s[1:]
    return Ln(s.lstrip(), bold, bold >= 1, ind)


def fix_ocr_l(text: str) -> str:
    return OCR_L.sub("I", text)


def est_tokens(s: str) -> int:
    return int(len(s.split()) * 1.35) + 1


def short_title(first_line: str) -> str:
    """'Pre-existing Disease means any ...' -> 'Pre-existing Disease'."""
    m = re.search(r"\s(?:means|refers to|shall mean|is defined as|is an?|is the)\b", first_line[:90])
    t = first_line[: m.start()] if m else first_line
    if not m and ": " in t and not re.match(r"(?i)code\b", t):      # "Code- Excl01: Pre-Existing Diseases" stays whole
        t = t.split(": ", 1)[0]
    t = t.strip().rstrip(":").strip()
    return t if len(t) <= 100 else t[:97].rstrip() + "..."


def _norm(s: str) -> str:
    return re.sub(r"\d+", "#", s.strip())


def find_boilerplate(pages: list[list[str]]) -> set[str]:
    """Running headers/footers: lines (page numbers normalised) that repeat on >=40% of pages.

    First and last lines of a page count whatever they are. A line in the MIDDLE of the page counts too
    (a multi-line letterhead is printed at the top of every page), but only if it is not list/heading
    syntax and has >= 4 characters, so short repeated markers ('a.', 'Nil') are never dropped."""
    if len(pages) < 4:
        return set()
    need = 0.4 * len(pages)
    edge: Counter = Counter()
    anywhere: Counter = Counter()
    for lines in pages:
        if not lines:
            continue
        for ln in {_norm(lines[0]), _norm(lines[-1])}:
            edge[ln] += 1
        for ln in {_norm(x) for x in lines}:
            if len(ln) >= 4 and not (MARKER_ALONE.match(ln) or ITEM.match(ln) or HEAD_MULTI.match(ln)
                                     or HEAD_TOP.match(ln)):
                anywhere[ln] += 1
    return {ln for ln, c in edge.items() if c >= need} | {ln for ln, c in anywhere.items() if c >= need}


def join_markers(lines: list[str]) -> list[str]:
    """'a.' on its own line + next line  ->  'a. next line'."""
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if MARKER_ALONE.match(ln) and i + 1 < len(lines):
            nxt = lines[i + 1]
            out.append(Ln(f"{ln} {nxt}", getattr(nxt, "bold", 0), getattr(ln, "mb", False), getattr(ln, "ind", 0)))
            i += 2
        else:
            out.append(ln)
            i += 1
    return out


def check_seq(seq: list[int], last: list[int], strict_start: bool) -> str | None:
    """'ok' / 'gap' if this heading follows the numbering sequence, else None."""
    if not last:
        return "ok" if (not strict_start or seq == [1]) else None
    d = len(seq)
    if d > len(last) + 1 or seq[:-1] != last[: d - 1]:
        return None
    if d == len(last) + 1:                      # first child of the current clause
        return "ok" if seq[-1] == 1 else None
    ref = last[d - 1]
    if seq[-1] == ref + 1:
        return "ok"
    tolerance = {1: 3, 2: 5}.get(d, 50)         # deeper numbers are far less likely to be false positives
    if ref < seq[-1] <= ref + tolerance:        # skipped numbers: accept, but report them
        return "gap"
    return None


# ---------------------------------------------------------------- clause splitting
@dataclass
class Clause:
    number: str
    first_line: str
    path: list[tuple[str, str]]
    page: int
    body: list[tuple[int, str]] = field(default_factory=list)
    has_children: bool = False
    show_number: bool = True      # False for unnumbered units (defined terms): the text starts with the term itself


def split_clauses(pages: list[str], strict_start: bool = True, extra_boilerplate=(),
                  check_top_level: bool = True, mode: str = "auto"):
    return split_clauses_ex(pages, strict_start, extra_boilerplate, check_top_level, mode)[:3]


def split_clauses_ex(pages: list[str], strict_start: bool = True, extra_boilerplate=(),
                     check_top_level: bool = True, mode: str = "auto"):
    """-> (clauses, rejected, gaps, mode_used). mode: numbered | outline | auto.

    auto: try numbered headings (2.1.33, 5.1.2); when that finds far fewer clauses than the document has pages
    and the PDF carries bold typesetting, use the typeset outline (bold a. / i. / 1. headings, bold defined terms)."""
    raw = [[parse_line(re.sub(r"\s+", " ", ln).strip()) for ln in p.splitlines() if ln.strip()] for p in pages]
    auto = find_boilerplate(raw)
    patterns = list(DEFAULT_BOILERPLATE) + list(extra_boilerplate)
    clean = []
    for lines in raw:
        keep = [ln for ln in lines if _norm(ln) not in auto and not any(r.search(ln) for r in patterns)]
        clean.append(join_markers(keep))

    if mode == "outline":
        return (*split_outline(clean), "outline")
    result = _split_numbered(clean, strict_start, check_top_level)
    if mode == "auto" and len(result[0]) < max(5, len(pages) // 3) and any(ln.bold for p in clean for ln in p):
        outline = split_outline(clean)
        if len(outline[0]) > len(result[0]):
            return (*outline, "outline")
    return (*result, "numbered")


def _split_numbered(clean: list[list[str]], strict_start: bool, check_top_level: bool):
    # Every heading-like line in the document, used to look ahead.
    cands = []
    for pno, lines in enumerate(clean, start=1):
        for idx, ln in enumerate(lines):
            hm = HEAD_MULTI.match(ln) or HEAD_TOP.match(ln)
            if hm:
                cands.append(((pno, idx), [int(x) for x in hm["num"].split(".")]))

    pos = {k: i for i, (k, _) in enumerate(cands)}

    def top_level_supported(key, n: int) -> bool:
        """Is the bare 'N.' at `key` a real section rather than an item of a numbered list?

        1. Real sections have a first child: 'N.1' appears before any other top-level 'N.' or larger.
           (If a list ends exactly at N, the later, real heading wins.)
        2. Some sections have no subsections. They count as real only if the previous heading-like line is
           not 'N-1.' (that would make this a list continuation) and the next top-level number, after
           skipping restarted lists (1. 2. 3. ...), is N+1 or the document ends.
        """
        i = pos[key]
        prev = cands[i - 1][1] if i > 0 else None
        j, run = i + 1, 0                     # run = last number of a list restarted at 1 (0: no list)
        while j < len(cands):
            seq = cands[j][1]
            if seq == [n, 1]:
                return True
            if len(seq) == 1:
                if seq[0] == 1:
                    run = 1
                    j += 1
                    continue
                if run and seq[0] == run + 1 and not (j + 1 < len(cands) and cands[j + 1][1] == [seq[0], 1]):
                    run += 1
                    j += 1
                    continue
                run = 0
                if seq[0] >= n:
                    break
            j += 1
        if n > 1 and prev is not None and prev == [n - 1]:
            return False
        nxt = cands[j][1] if j < len(cands) else None
        return nxt is None or nxt == [n + 1]

    clauses: list[Clause] = []
    cur: Clause | None = None
    last: list[int] = []
    stack: list[tuple[int, str, str]] = []     # (depth, number, short title)
    rejected, gaps = [], []
    for pno, lines in enumerate(clean, start=1):
        for idx, ln in enumerate(lines):
            m = HEAD_MULTI.match(ln) or HEAD_TOP.match(ln)
            if m and (TITLE_START.match(m["title"]) or DOTTED_HEAD.match(ln)):
                seq = [int(x) for x in m["num"].split(".")]
                verdict = check_seq(seq, last, strict_start)
                if (verdict and len(seq) == 1 and seq != [1] and check_top_level
                        and not top_level_supported((pno, idx), seq[0])):
                    verdict = None
                if verdict:
                    if verdict == "gap":
                        gaps.append((pno, m["num"], ln[:70]))
                    d = len(seq)
                    if cur is not None and d == len(last) + 1:
                        cur.has_children = True
                    stack = [e for e in stack if e[0] < d] + [(d, m["num"], short_title(m["title"]))]
                    cur = Clause(m["num"], m["title"].strip(), [(n, t) for _, n, t in stack], pno)
                    clauses.append(cur)
                    last = seq
                    continue
                rejected.append((pno, ln[:90]))
            elif m and "." in m["num"]:
                rejected.append((pno, "[odd title] " + ln[:80]))
            if cur is not None:
                cur.body.append((pno, ln))
    return clauses, rejected, gaps


# ---------------------------------------------------------------- outline mode (typeset headings)
# For wordings whose sections are not numbered 1.2.3 but lettered / roman / numbered in turn:
#   e. EXCLUSIONS UNDER THE POLICY  >  i. Standard Exclusion  >  1. Code- Excl01: Pre-Existing Diseases  >  a. b. c.
# The same markers are also plain list items, so numbering alone cannot tell them apart. What does: a heading's
# marker or title is set in bold, and a list item's is not. Levels come from nesting, not from a fixed ranking:
# a new heading of the same kind as an open one (ii. after i., d. after c., 15. after 14.) replaces it, and a
# heading of a new kind opens a level below the current one. Bold defined terms ("Medical Expenses means ...")
# are units of their own under the current heading.
OUT_MARK = re.compile(r"^(?P<m>\d{1,3}|[a-z]|[ivx]{2,5})\.\s+(?P<t>\S.*)$")
TERM_VERB = re.compile(r"^[“\"'‘(]?[A-Z][^.:;]{0,90}?\s(?:means|shall mean|mean|refers to|shall include|shall|includes|"
                       r"is defined as)\b")
_TOL = {"letter": 2, "roman": 2, "num": 5}


def _marker_kind(m: str, stack: list) -> str:
    if m.isdigit():
        return "num"
    if len(m) > 1:
        return "roman"
    if m in "ivx":                          # 'i.' after the letter heading 'h.' is a letter, otherwise a roman numeral
        prev = chr(ord(m) - 1)
        return "letter" if any(e[0] == "letter" and e[1] == prev for e in stack) else "roman"
    return "letter"


def _ordinal(kind: str, m: str):
    if kind == "num":
        return int(m)
    if kind == "letter":
        return ord(m) - 96
    return ROMANS.index(m) + 1 if m in ROMANS else None


def _mk(entry) -> str:
    """Marker shown in the section path: 'e.', 'iii.', '15.'; a promoted title has none."""
    return "" if entry[0] == "title" else entry[1] + "."


def _ttl(text: str) -> str:
    t = text.strip()
    return t if len(t) <= 100 else t[:97].rstrip() + "..."


def _wrap_ok(first: str, nxt: str, is_term: bool) -> bool:
    """Is `nxt` the continuation of a heading / term line that wrapped onto a second line?"""
    if OUT_MARK.match(nxt):
        return False
    if first.count("(") > first.count(")"):
        return True
    if re.search(r"[.:;)]$", first):
        return False
    if not is_term and nxt[:1].islower():                    # "Code- Excl05: ... Rest Cure," / "rehabilitation and respite care"
        return True
    if is_term:
        return nxt.bold >= 1 and not TERM_VERB.match(first)
    return nxt.bold == 2


def split_outline(clean: list[list[str]]):
    clauses: list[Clause] = []
    rejected: list[tuple[int, str]] = []
    stack: list[list] = []                       # [kind, marker, ordinal, Clause]
    slugs: Counter = Counter()
    cur: Clause | None = None
    cur_is_term, wrap_left, cur_ind = False, 0, 0
    for pno, lines in enumerate(clean, start=1):
        for ln in lines:
            if wrap_left and cur is not None and _wrap_ok(cur.first_line, ln, cur_is_term):
                cur.first_line = f"{cur.first_line} {ln}"
                if not cur_is_term:
                    cur.path[-1] = (cur.path[-1][0], _ttl(cur.first_line))
                wrap_left -= 1
                continue
            wrap_left = 0
            m = OUT_MARK.match(ln)
            if m and (getattr(ln, "mb", False) or getattr(ln, "bold", 0) == 2):
                kind = _marker_kind(m["m"], stack)
                o = _ordinal(kind, m["m"])
                ok, idx, promote = o is not None, None, False
                if ok:
                    same = [i for i, e in enumerate(stack) if e[0] == kind]
                    # the next heading of this kind at the NEAREST open level where it follows in sequence
                    # (ii. after the inner i., or after the outer i. once the inner list is over)
                    ind = getattr(ln, "ind", 0)
                    cands = [i for i in reversed(same) if stack[i][2] < o <= stack[i][2] + _TOL[kind]]
                    # several open levels could take this heading by number alone: the one at the same indent wins;
                    # when only one fits by number it is accepted whatever the indent
                    near = [i for i in cands if abs(stack[i][4] - ind) <= 1]
                    idx = (near or cands or [None])[0]
                    if idx is not None:
                        pass
                    elif same:
                        # a list of the same kind that restarts at 1: either it opens right under a heading (nested), or it
                        # follows an unnumbered bold title ("OPTIONAL COVERS") that becomes the heading of the new list
                        nested = cur is not None and not cur_is_term and not cur.body
                        promote = (o == 1 and cur is not None and cur_is_term and not TERM_VERB.match(cur.first_line)
                                   and len(cur.body) <= 12)
                        ok = o == 1 and (nested or promote)
                    else:
                        ok = o <= 3 or not stack                                 # a list below the current heading starts at 1
                if ok:
                    if promote:                         # the title becomes a heading, nested under the current heading ...
                        ti = max((i for i, e in enumerate(stack) if e[0] == "title"), default=None)
                        if ti is not None and all(e[0] == kind for e in stack[ti + 1:]):
                            del stack[ti:]              # ... unless it follows another title's list: then it is that title's sibling
                        slug = cur.number.rsplit("/", 1)[-1]
                        parent = stack[-1][3] if stack else None
                        cur.number = f"{parent.number}.{slug}" if parent else slug
                        cur.path = [(_mk(e), _ttl(e[3].first_line)) for e in stack] + [("", _ttl(cur.first_line))]
                        cur.has_children = True
                        if parent:
                            parent.has_children = True
                        stack.append(["title", slug, 0, cur, cur_ind])
                    if idx is not None:
                        del stack[idx:]
                    if stack:
                        stack[-1][3].has_children = True
                    number = ".".join([e[1] for e in stack] + [m["m"]])
                    path = [(_mk(e), _ttl(e[3].first_line)) for e in stack] + [(m["m"] + ".", _ttl(m["t"]))]
                    cur = Clause(number, m["t"].strip(), path, pno)
                    clauses.append(cur)
                    stack.append([kind, m["m"], o, cur, getattr(ln, "ind", 0)])
                    cur_is_term, wrap_left = False, 2
                    continue
                rejected.append((pno, "[outline] " + ln[:80]))
            elif stack and not m and getattr(ln, "bold", 0) >= 1 and (
                    TERM_VERB.match(ln) or (ln.bold == 2 and len(ln.split()) <= 10 and ln[:1].isupper()
                                            and not re.search(r"[.:;,]$", ln))):
                parent = stack[-1][3]
                parent.has_children = True
                slug = re.sub(r"[^a-z0-9]+", "-", short_title(ln).lower()).strip("-")[:40] or "term"
                slugs[(parent.number, slug)] += 1
                tag = slug if slugs[(parent.number, slug)] == 1 else f"{slug}-{slugs[(parent.number, slug)]}"
                path = [(_mk(e), _ttl(e[3].first_line)) for e in stack]
                cur = Clause(f"{parent.number}/{tag}", str(ln).strip(), path, pno, show_number=False)
                cur_ind = getattr(ln, "ind", 0)
                clauses.append(cur)
                cur_is_term, wrap_left = True, 2
                continue
            if cur is not None:
                cur.body.append((pno, ln))
    return clauses, rejected, []


# ---------------------------------------------------------------- sub-items and chunks
@dataclass
class Atom:
    level: int            # 0 plain text, 1 lettered item, 2 roman item
    marker: str
    text: str
    p0: int
    p1: int
    parent: str = ""      # for roman items: first words of the lettered item they belong to


class ItemTracker:
    """Decides whether 'i.' is the letter i or roman one, from what came before."""

    def __init__(self):
        self.last_letter: str | None = None
        self.last_roman = -1
        self.parent_text = ""

    def classify(self, m: str, text: str) -> int:
        if m.isdigit():                         # 1. 2. 3. lists: always first-level items
            self.last_letter, self.last_roman, self.parent_text = None, -1, text[:120]
            return 1
        is_roman = m in ROMANS
        nxt_roman = ROMANS[self.last_roman + 1] if self.last_roman + 1 < len(ROMANS) else None
        nxt_letter = chr(ord(self.last_letter) + 1) if self.last_letter else "a"
        if is_roman and self.last_roman >= 0 and m == nxt_roman:
            level = 2
        elif len(m) == 1 and m == nxt_letter:
            level = 1
        elif is_roman and m == "i":
            level = 2
        else:
            level = 1 if len(m) == 1 else 2
        if level == 1:
            self.last_letter, self.last_roman, self.parent_text = m, -1, text[:120]
        else:
            self.last_roman = ROMANS.index(m) if is_roman else self.last_roman + 1
        return level


def split_inline_numbered(num: int, text: str) -> list[tuple[int, str]]:
    """'Oral Chemotherapy 7. Robotic surgeries 8. Radio Surgeries' (item 6) -> items 6, 7, 8.
    Only the exact next number, followed by a capital letter or '(', starts a new item."""
    out = []
    while True:
        m = re.search(rf"\s{num + 1}\.\s+(?=[A-Z(])", text)
        if not m:
            break
        out.append((num, text[:m.start()].rstrip()))
        text, num = text[m.end():], num + 1
    return out + [(num, text)]


def to_atoms(body: list[tuple[int, str]]) -> list[Atom]:
    atoms: list[Atom] = []
    tr = ItemTracker()
    for page, ln in body:
        m = ITEM.match(ln)
        if m:
            level = tr.classify(m["m"], m["t"])
            if m["m"].isdigit():                # several numbered items printed on one line
                for k, (num, text) in enumerate(split_inline_numbered(int(m["m"]), m["t"])):
                    atoms.append(Atom(1, str(num), text, page, page, ""))
                continue
            atoms.append(Atom(level, m["m"], m["t"], page, page, tr.parent_text if level == 2 else ""))
        elif NOTE.match(ln) or not atoms:
            atoms.append(Atom(0, "", ln, page, page))
        else:                                   # wrapped line: continues the previous item
            atoms[-1].text += " " + ln
            atoms[-1].p1 = page
    return atoms


def render(a: Atom) -> str:
    if a.level == 0:
        return a.text
    pad = "  " if a.level == 2 else ""
    return f"{pad}({a.marker}) {a.text}" if a.marker else f"{pad}... {a.text}"


def explode(a: Atom, limit: int) -> list[Atom]:
    """Split an atom that alone exceeds the limit: at sentence ends, then (last resort) by words."""
    if est_tokens(a.text) <= limit:
        return [a]
    pieces: list[str] = []
    buf = ""
    for sent in re.split(r"(?<=[.;])\s+(?=[A-Z(\d])", a.text):
        if buf and est_tokens(f"{buf} {sent}") > limit:
            pieces.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}".strip()
    pieces.append(buf)
    final: list[str] = []
    for piece in pieces:
        words = piece.split()
        step = max(1, int(limit / 1.35) - 1)
        final += [" ".join(words[i:i + step]) for i in range(0, len(words), step)] if est_tokens(piece) > limit else [piece]
    return [Atom(a.level, a.marker if i == 0 else "", t, a.p0, a.p1, a.parent) for i, t in enumerate(final)]


def clause_chunks(c: Clause, max_tokens: int) -> list[dict]:
    head = f"{c.number} {c.first_line}" if c.show_number else c.first_line
    atoms = [piece for a in to_atoms(c.body) for piece in explode(a, max_tokens - est_tokens(head) - 5)]
    if c.has_children and not atoms:
        return []                               # pure container heading: its children carry the content
    parts: list[list[tuple[str, int, int]]] = [[]]   # each part: list of (line, page0, page1)
    cur_tok = est_tokens(head)
    for a in atoms:
        line, t = render(a), est_tokens(render(a))
        if parts[-1] and cur_tok + t > max_tokens:
            parts.append([])
            cur_tok = est_tokens(head) + 4
            if a.level == 2 and a.parent:       # continuing mid-list: restate the parent item
                ctx = f"(...) {a.parent}"
                parts[-1].append((ctx, a.p0, a.p0))
                cur_tok += est_tokens(ctx)
        parts[-1].append((line, a.p0, a.p1))
        cur_tok += t
    out = []
    n = len(parts)
    for k, part in enumerate(parts, start=1):
        lines = [head if k == 1 else f"{head}  [part {k}/{n}]"] + [ln for ln, _, _ in part]
        pages = [c.page] + [p for _, p0, p1 in part for p in (p0, p1)]
        out.append({"part": f"{k}/{n}", "text": "\n".join(lines),
                    "page_start": min(pages), "page_end": max(pages)})
    return out


def build_records(clauses: list[Clause], meta: dict, max_tokens: int) -> list[dict]:
    label = f"{meta.get('plan') or meta['doc_id']} ({meta['insurer']})" if meta.get("insurer") else meta["doc_id"]
    records = []
    for c in clauses:
        # the code may sit on a wrapped second line of the heading, so also scan body lines up to the first list item
        lead = [c.first_line]
        for _, ln in c.body[:3]:
            if ITEM.match(ln):
                break
            lead.append(ln)
        code = EXCL_CODE.search(" ".join(lead))
        excl = re.sub(r"\s", "", code.group(1)).capitalize() if code else None
        path = [f"{n} {t}".strip() for n, t in c.path]
        for ch in clause_chunks(c, max_tokens):
            suffix = "" if ch["part"] == "1/1" else f"#{ch['part'].split('/')[0]}"
            records.append({
                "chunk_id": f"{meta['doc_id']}:{c.number}{suffix}",
                "doc_id": meta["doc_id"], "category": meta.get("category", ""),
                "insurer": meta.get("insurer", ""), "plan": meta.get("plan", ""),
                "uin": meta.get("uin", ""), "doc_type": meta.get("doc_type", ""),
                "chunk_type": "clause", "authoritative": True,
                "clause_number": c.number, "clause_title": short_title(c.first_line),
                "section_path": path, "excl_code": excl, "part": ch["part"],
                "page_start": ch["page_start"], "page_end": ch["page_end"],
                "est_tokens": est_tokens(ch["text"]),
                "text": ch["text"],
                "embed_text": f"{label} | {' > '.join(path)}\n{ch['text']}",
            })
    return records


# ---------------------------------------------------------------- IO + CLI
def process_page(n: int, lines: list, width: float, height: float, page_tables: list,
                 sidebar: bool, state: dict):
    """One page -> (main_text, [panel texts]); fills in header/title of its tables. No PDF library needed.

    Lines inside a table's bounding box are taken out of the running text (they become table-row chunks),
    then side-panel detection runs on what is left. `state` carries the header/title of a table that
    continues on the next page."""
    import layout, tables as tb
    def inside(l):
        cx, cy = (l.x0 + l.x1) / 2, (l.y0 + l.y1) / 2
        return any(t.bbox[0] - 2 <= cx <= t.bbox[2] + 2 and t.bbox[1] - 2 <= cy <= t.bbox[3] + 2 for t in page_tables)
    outside = [l for l in lines if not inside(l)]
    if sidebar:
        main, panels, _ = layout.split_page(outside, width, height)
    else:
        main, panels = "\n".join(l.styled() for l in outside), []
    if not page_tables:
        state.update(header=None, title="")
    for t in page_tables:
        hdr, body, cont = tb.resolve_header(t.rows, state.get("header"))
        state["header"] = hdr or state.get("header")
        t.continued = cont
        t.header, t.body = tb.unfold_repeated(hdr, body)
        title, t.anchor = tb.title_above(outside, t.bbox,
                                         skip=lambda x: any(r.search(x) for r in DEFAULT_BOILERPLATE) or _norm(x) in state.get("boiler", ()))
        if cont and not title:
            title = state.get("title", "")      # a continuation page repeats nothing: reuse the table's title
        t.title = title
        state["title"] = title                  # a new table never inherits the previous table's title
    return main, panels


def load_document(src: Path, sidebar: str = "auto", tables_mode: str = "auto"):
    """-> (pages_main_text, panels, tables). Panels and tables are taken out of the main text."""
    if src.suffix.lower() != ".pdf":
        return src.read_text(encoding="utf-8").split("\f"), [], []
    import fitz  # PyMuPDF
    import layout, tables as tb
    pages, panels, found_tables = [], [], []
    state: dict = {}
    with fitz.open(src) as doc:
        first = [(layout.lines_from_fitz(pg), pg.rect.width, pg.rect.height) for pg in doc]
        state["boiler"] = find_boilerplate([[re.sub(r"\s+", " ", l.text).strip() for l in ls] for ls, _, _ in first])
        edges = layout.doc_edges([layout.page_edges(ls, w, h) for ls, w, h in first])
        for n, page in enumerate(doc, start=1):
            if sidebar == "off" and tables_mode == "off":
                pages.append(page.get_text())
                continue
            page_tables = tb.from_fitz(page, n) if tables_mode == "auto" else []
            page_lines = layout.lines_from_fitz(page)
            layout.assign_indents(page_lines, page.rect.width, page.rect.height, edges)
            main, found, = process_page(n, page_lines, page.rect.width, page.rect.height,
                                        page_tables, sidebar == "auto", state)
            pages.append(main)
            panels += [{"page": n, "text": t} for t in found]
            found_tables += page_tables
    if found_tables:                                # resolve wrapped-word hyphens in cells from the document's own spelling
        vocab = tb.build_vocab(pages + [c for t in found_tables for r in t.rows for c in r if c and "- " not in c])
        fx = lambda s: tb.repair_wraps(s, vocab)  # noqa: E731
        for t in found_tables:
            t.title = fx(t.title)
            t.header = [fx(c) for c in t.header] if t.header else t.header
            t.body = [[fx(c) for c in r] for r in t.body]
    return pages, panels, found_tables


def owner_clause(t, clauses: list):
    """The clause a table belongs to: the one whose text contains the line directly above the table.
    A table at the top of a page continues the clause that was open when the previous page ended."""
    norm = lambda x: re.sub(r"\s+", " ", fix_ocr_l(x)).strip()  # noqa: E731
    before = [c for c in clauses if c.page <= t.page]
    if t.anchor:
        a = norm(t.anchor)
        for c in reversed(before):
            if c.page == t.page and a.endswith(norm(c.first_line)):          # the heading itself is right above
                return c
            if any(pg == t.page and norm(ln) == a for pg, ln in c.body):    # clause may have started pages earlier
                return c
    else:
        earlier = [c for c in before if c.page < t.page]
        if earlier:
            return earlier[-1]
    return before[-1] if before else None


def build_table_records(tbls: list, clauses: list, meta: dict, max_tokens: int) -> list[dict]:
    """Row-level chunks for ruled tables. Rows keep their column labels and stay whole."""
    import tables as tb
    label = f"{meta.get('plan') or meta['doc_id']} ({meta['insurer']})" if meta.get("insurer") else meta["doc_id"]
    out, per_page = [], Counter()
    for t in tbls:
        per_page[t.page] += 1
        rendered = [tb.render_row(t.header, r) for r in t.body]
        owner = owner_clause(t, clauses)
        path = [f"{n} {tt}" for n, tt in owner.path] if owner else []
        cols = ", ".join(c for c in (t.header or []) if c)[:100]
        title = t.title or (f"Table ({cols})" if cols else "Table")
        chunks = tb.pack_rows(title, rendered, max_tokens)
        for j, text in enumerate(chunks, start=1):
            suffix = "" if len(chunks) == 1 else f"#{j}"
            out.append({
                "chunk_id": f"{meta['doc_id']}:table-p{t.page}-{per_page[t.page]}{suffix}",
                "doc_id": meta["doc_id"], "category": meta.get("category", ""), "insurer": meta.get("insurer", ""),
                "plan": meta.get("plan", ""), "uin": meta.get("uin", ""), "doc_type": meta.get("doc_type", ""),
                "chunk_type": "table", "authoritative": True,
                "clause_number": owner.number if owner else "", "clause_title": title,
                "section_path": path, "excl_code": None, "part": f"{j}/{len(chunks)}",
                "page_start": t.page, "page_end": t.page, "est_tokens": est_tokens(text), "text": text,
                "embed_text": f"{label} | {' > '.join(path + [title])}\n{text}",
            })
    return out


def build_panel_records(panels: list[dict], records: list[dict], meta: dict, max_tokens: int) -> list[dict]:
    """Side panels ("Simplified for you") become their own chunks. They are plain-language explanations,
    not binding policy text, so they are flagged authoritative=False and never mixed into a clause."""
    label = f"{meta.get('plan') or meta['doc_id']} ({meta['insurer']})" if meta.get("insurer") else meta["doc_id"]
    out = []
    for k, pn in enumerate(panels, start=1):
        page = pn["page"]
        near = sorted({r["clause_number"] for r in records
                       if r.get("chunk_type", "clause") == "clause" and r["page_start"] <= page <= r["page_end"]},
                      key=lambda c: [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"[./]", c)])[:8]
        pieces = [a.text for a in explode(Atom(0, "", pn["text"], page, page), max_tokens - 12)]
        for j, text in enumerate(pieces, start=1):
            suffix = "" if len(pieces) == 1 else f"#{j}"
            out.append({
                "chunk_id": f"{meta['doc_id']}:panel-p{page}-{k}{suffix}",
                "doc_id": meta["doc_id"], "category": meta.get("category", ""), "insurer": meta.get("insurer", ""),
                "plan": meta.get("plan", ""), "uin": meta.get("uin", ""), "doc_type": meta.get("doc_type", ""),
                "chunk_type": "simplified_panel", "authoritative": False,
                "clause_number": "", "clause_title": "Simplified explanation (side panel)",
                "section_path": [], "adjacent_clauses": near, "excl_code": None,
                "part": f"{j}/{len(pieces)}", "page_start": page, "page_end": page,
                "est_tokens": est_tokens(text), "text": text,
                "embed_text": f"{label} | Simplified explanation (side panel, page {page})\n{text}",
            })
    return out


def load_meta(manifest: Path, doc_id: str) -> dict:
    meta = {"doc_id": doc_id}
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if (row.get("doc_id") or "").strip() == doc_id:
                    meta.update({k: (row.get(k) or "").strip()
                                 for k in ("category", "insurer", "plan", "uin", "doc_type")})
                    return meta
    print(f"warning: doc_id '{doc_id}' not found in {manifest}; metadata will be blank", file=sys.stderr)
    return meta


def quality_report(records, clauses, pages, tbls, panels, rejected, gaps, mode, max_tokens, n_fixed=0) -> str:
    """One compact block with the numbers that show whether a parse can be trusted."""
    by_type = Counter(r.get("chunk_type", "clause") for r in records)
    sizes = sorted(r["est_tokens"] for r in records) or [0]
    q = lambda f: sizes[min(len(sizes) - 1, int(f * len(sizes)))]  # noqa: E731
    ids = Counter(r["chunk_id"] for r in records)
    dups = sorted(i for i, c in ids.items() if c > 1)
    covered = set()
    for r in records:
        covered.update(range(r["page_start"], r["page_end"] + 1))
    blank = {i for i, t in enumerate(pages, 1) if len(t.split()) < 15}
    uncovered = [i for i in range(1, len(pages) + 1) if i not in covered and i not in blank]
    over = [r for r in records if r["est_tokens"] > 1.05 * max_tokens]
    tiny = sorted((r for r in records if r["est_tokens"] < 25), key=lambda r: r["est_tokens"])
    codes = Counter(r["excl_code"] for r in records if r["excl_code"])
    expected = [f"Excl{n:02d}" for n in range(1, 19)]
    missing = [c for c in expected if c not in codes]
    repeated = sorted(c for c, n in codes.items() if n > 1)
    clause_recs = [r for r in records if r.get("chunk_type", "clause") == "clause"]
    tbl_recs = [r for r in records if r.get("chunk_type") == "table"]
    no_title = sum(1 for t in tbls if not t.title)
    no_header = sum(1 for t in tbls if not t.header)
    parts = sum(1 for r in clause_recs if r["part"] != "1/1")
    sid = lambda r: r["chunk_id"].split(":", 1)[1]  # noqa: E731
    L = ["", "=== QUALITY REPORT " + "=" * 50,
         f"Mode: {mode} | pages: {len(pages)} | clauses: {len(clauses)} | chunks: {len(records)} "
         f"({', '.join(f'{k}: {v}' for k, v in sorted(by_type.items()))})",
         f"Authoritative chunks: {sum(1 for r in records if r['authoritative'])} | "
         f"non-authoritative (side panels): {sum(1 for r in records if not r['authoritative'])}",
         f"Chunk size (approx tokens): min {sizes[0]} | p10 {q(0.1)} | median {int(statistics.median(sizes))} | "
         f"p90 {q(0.9)} | max {sizes[-1]}   (limit {max_tokens})",
         f"  oversized (> limit +5%): {len(over)}" + (f"  e.g. {', '.join(sid(r) for r in over[:4])}" if over else "")
         + f" | tiny (< 25 tokens): {len(tiny)}" + (f"  e.g. {', '.join(sid(r) for r in tiny[:4])}" if tiny else ""),
         f"  clauses split into parts: {parts} chunks",
         f"Exclusion codes: {len(codes)} of 18 found" + (f" | not in this document: {', '.join(missing)}" if missing else "")
         + (f" | appear more than once: {', '.join(repeated)}" if repeated else ""),
         f"Tables: {len(tbls)} on {len({t.page for t in tbls})} pages -> {len(tbl_recs)} chunks | "
         f"without a title: {no_title} | without a header: {no_header}",
         f"Side panels: {len(panels)} on {len({p['page'] for p in panels})} pages",
         f"Rejected heading-like lines: {len(rejected)} | numbering gaps: {len(gaps)} | l->I repairs: {n_fixed}",
         f"Duplicate chunk ids: {len(dups)}" + (f"  {', '.join(dups[:5])}" if dups else "   OK"),
         f"Pages with no chunk (excluding near-blank pages): {len(uncovered)}"
         + (f"  {uncovered[:15]}" if uncovered else "   OK"),
         "=" * 70]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="PDF, or .txt with pages separated by form feed")
    ap.add_argument("--doc-id", required=True, help="doc_id from sources.csv")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "raw" / "sources.csv")
    ap.add_argument("--max-tokens", type=int, default=350, help="split clauses longer than this (approx tokens)")
    ap.add_argument("--out", type=Path, default=None, help="default: data/processed/<doc_id>.chunks.jsonl")
    ap.add_argument("--partial", action="store_true", help="input is an excerpt: accept any first heading")
    ap.add_argument("--show", metavar="CLAUSE", help="print the chunk(s) of one clause, e.g. 5.1.2")
    ap.add_argument("--no-top-level-check", action="store_true",
                    help="accept bare 'N.' headings without requiring an 'N.1' child (documents without subsections)")
    ap.add_argument("--sidebar", choices=["auto", "off"], default="auto",
                    help="auto: detect side panels and store them as separate chunks; off: plain text extraction")
    ap.add_argument("--tables", choices=["auto", "off"], default="auto",
                    help="auto: ruled tables become row-level chunks (and leave the running text); off: plain text")
    ap.add_argument("--mode", choices=["auto", "numbered", "outline"], default="auto",
                    help="numbered: 2.1.33-style headings; outline: bold a./i./1. headings and bold defined terms; "
                         "auto: numbered, and outline when numbering finds far too few clauses")
    ap.add_argument("--no-fix-l", action="store_true", help="do not repair 'l' misread for 'I' (ln -> In, lf -> If)")
    ap.add_argument("--debug", action="store_true", help="list rejected heading-like lines and number gaps")
    args = ap.parse_args(argv)

    pages, panels, tbls = load_document(args.source, args.sidebar, args.tables)
    n_fixed = sum(len(OCR_L.findall(t)) for t in pages) + sum(len(OCR_L.findall(pn["text"])) for pn in panels)
    if not args.no_fix_l:
        pages = [fix_ocr_l(t) for t in pages]
        panels = [{**pn, "text": fix_ocr_l(pn["text"])} for pn in panels]
        for t in tbls:
            t.title, t.anchor = fix_ocr_l(t.title), fix_ocr_l(t.anchor)
            t.header = [fix_ocr_l(c) for c in t.header] if t.header else t.header
            t.body = [[fix_ocr_l(c) for c in r] for r in t.body]
    meta = load_meta(args.manifest, args.doc_id)
    clauses, rejected, gaps, mode = split_clauses_ex(pages, strict_start=not args.partial,
                                                     check_top_level=not args.no_top_level_check, mode=args.mode)
    records = build_records(clauses, meta, args.max_tokens)
    records += build_panel_records(panels, records, meta, args.max_tokens)
    records += build_table_records(tbls, clauses, meta, args.max_tokens)

    out = args.out or REPO_ROOT / "data" / "processed" / f"{args.doc_id}.chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    toks = [r["est_tokens"] for r in records] or [0]
    print(f"Pages: {len(pages)} | numbered clauses: {len(clauses)} [{mode} mode] | chunks: {len(records)} -> {out}")
    print(f"Letter 'l' -> 'I' repairs: {0 if args.no_fix_l else n_fixed}" + (" (disabled)" if args.no_fix_l else ""))
    if args.tables == "auto":
        tp = sorted({t.page for t in tbls})
        print(f"Tables: {len(tbls)} on {len(tp)} page(s)" + (f": {tp}" if tp else ""))
        if args.debug:
            for t in tbls:
                o = owner_clause(t, clauses)
                print(f"  table p{t.page}: {len(t.body)} rows, in clause {o.number if o else '?'}, "
                      f"header={(t.header or [])[:4]}, title={t.title[:60]!r}" + (" (continued)" if t.continued else ""))
    if args.sidebar == "auto":
        pg = sorted({p["page"] for p in panels})
        print(f"Side panels: {len(panels)} on {len(pg)} page(s)" + (f": {pg}" if pg else ""))
    print(f"Chunk size (approx tokens): min {min(toks)} | median {int(statistics.median(toks))} | max {max(toks)}")
    seen = UIN_IN_TEXT.search("\n".join(pages[:3]))
    if seen and meta.get("uin") and seen.group(1) != meta["uin"]:
        print(f"WARNING: UIN printed in the PDF is {seen.group(1)} but sources.csv says {meta['uin']}")
    elif seen:
        print(f"UIN in PDF: {seen.group(1)}")
    codes = sorted({r["excl_code"] for r in records if r["excl_code"]})
    print(f"Exclusion codes found: {', '.join(codes) if codes else 'none'}")
    print(f"Rejected heading-like lines: {len(rejected)} | numbering gaps: {len(gaps)}"
          + ("" if args.debug or not (rejected or gaps) else "   (use --debug to list)"))
    if args.debug:
        for p, ln in rejected:
            print(f"  rejected  p{p}: {ln}")
        for p, num, ln in gaps:
            print(f"  gap       p{p}: {num} | {ln}")
    outline = [c for c in clauses if c.number.count(".") <= 1 and "/" not in c.number]
    print(f"Outline (sections and subsections, {len(outline)} of {len(clauses)} clauses):")
    for c in outline[:80]:
        print(f"  p{c.page:<3} {c.number:<10} {short_title(c.first_line)[:70]}")
    big = sorted(records, key=lambda r: -r["est_tokens"])[:3]
    print("Largest chunks:", ", ".join(f"{r['chunk_id'].split(':', 1)[1]} ({r['est_tokens']})" for r in big))

    print(quality_report(records, clauses, pages, tbls, panels, rejected, gaps, mode, args.max_tokens,
                         0 if args.no_fix_l else n_fixed))

    if args.show:
        hits = [r for r in records if r["clause_number"] == args.show]
        if not hits:
            print(f"\nNo chunk for clause {args.show}")
        for r in hits:
            print(f"\n--- {r['chunk_id']}  pages {r['page_start']}-{r['page_end']}  excl_code={r['excl_code']} ---")
            print("SECTION PATH:", " > ".join(r["section_path"]))
            print(r["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())