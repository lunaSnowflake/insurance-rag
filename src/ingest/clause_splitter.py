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
def est_tokens(s: str) -> int:
    return int(len(s.split()) * 1.35) + 1


def short_title(first_line: str) -> str:
    """'Pre-existing Disease means any ...' -> 'Pre-existing Disease'."""
    m = re.search(r"\s(?:means|refers to|shall mean|is defined as|is an?|is the)\b", first_line[:90])
    t = first_line[: m.start()] if m else first_line
    if not m and ": " in t:
        t = t.split(": ", 1)[0]
    t = t.strip().rstrip(":").strip()
    return t if len(t) <= 100 else t[:97].rstrip() + "..."


def _norm(s: str) -> str:
    return re.sub(r"\d+", "#", s.strip())


def find_boilerplate(pages: list[list[str]]) -> set[str]:
    """First/last lines that repeat on >=40% of pages (page numbers normalised) are headers/footers."""
    if len(pages) < 4:
        return set()
    cnt: Counter = Counter()
    for lines in pages:
        if lines:
            for ln in {_norm(lines[0]), _norm(lines[-1])}:
                cnt[ln] += 1
    return {ln for ln, c in cnt.items() if c >= 0.4 * len(pages)}


def join_markers(lines: list[str]) -> list[str]:
    """'a.' on its own line + next line  ->  'a. next line'."""
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if MARKER_ALONE.match(ln) and i + 1 < len(lines):
            out.append(f"{ln} {lines[i + 1]}")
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


def split_clauses(pages: list[str], strict_start: bool = True, extra_boilerplate=(),
                  check_top_level: bool = True):
    raw = [[re.sub(r"\s+", " ", ln).strip() for ln in p.splitlines() if ln.strip()] for p in pages]
    auto = find_boilerplate(raw)
    patterns = list(DEFAULT_BOILERPLATE) + list(extra_boilerplate)
    clean = []
    for lines in raw:
        keep = [ln for ln in lines if _norm(ln) not in auto and not any(r.search(ln) for r in patterns)]
        clean.append(join_markers(keep))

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


def to_atoms(body: list[tuple[int, str]]) -> list[Atom]:
    atoms: list[Atom] = []
    tr = ItemTracker()
    for page, ln in body:
        m = ITEM.match(ln)
        if m:
            level = tr.classify(m["m"], m["t"])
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
    head = f"{c.number} {c.first_line}"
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
        path = [f"{n} {t}" for n, t in c.path]
        for ch in clause_chunks(c, max_tokens):
            suffix = "" if ch["part"] == "1/1" else f"#{ch['part'].split('/')[0]}"
            records.append({
                "chunk_id": f"{meta['doc_id']}:{c.number}{suffix}",
                "doc_id": meta["doc_id"], "category": meta.get("category", ""),
                "insurer": meta.get("insurer", ""), "plan": meta.get("plan", ""),
                "uin": meta.get("uin", ""), "doc_type": meta.get("doc_type", ""),
                "clause_number": c.number, "clause_title": short_title(c.first_line),
                "section_path": path, "excl_code": excl, "part": ch["part"],
                "page_start": ch["page_start"], "page_end": ch["page_end"],
                "est_tokens": est_tokens(ch["text"]),
                "text": ch["text"],
                "embed_text": f"{label} | {' > '.join(path)}\n{ch['text']}",
            })
    return records


# ---------------------------------------------------------------- IO + CLI
def load_pages(src: Path) -> list[str]:
    if src.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF
        with fitz.open(src) as doc:
            return [p.get_text() for p in doc]
    return src.read_text(encoding="utf-8").split("\f")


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
    ap.add_argument("--debug", action="store_true", help="list rejected heading-like lines and number gaps")
    args = ap.parse_args(argv)

    pages = load_pages(args.source)
    meta = load_meta(args.manifest, args.doc_id)
    clauses, rejected, gaps = split_clauses(pages, strict_start=not args.partial,
                                            check_top_level=not args.no_top_level_check)
    records = build_records(clauses, meta, args.max_tokens)

    out = args.out or REPO_ROOT / "data" / "processed" / f"{args.doc_id}.chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    toks = [r["est_tokens"] for r in records] or [0]
    print(f"Pages: {len(pages)} | numbered clauses: {len(clauses)} | chunks: {len(records)} -> {out}")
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
    outline = [c for c in clauses if c.number.count(".") <= 1]
    print(f"Outline (sections and subsections, {len(outline)} of {len(clauses)} clauses):")
    for c in outline[:80]:
        print(f"  p{c.page:<3} {c.number:<6} {short_title(c.first_line)[:70]}")
    big = sorted(records, key=lambda r: -r["est_tokens"])[:3]
    print("Largest chunks:", ", ".join(f"{r['chunk_id'].split(':', 1)[1]} ({r['est_tokens']})" for r in big))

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