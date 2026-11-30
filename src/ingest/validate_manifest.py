#!/usr/bin/env python3
"""Validate data/raw/sources.csv against the files actually on disk.

Run from anywhere; paths default to <repo>/data/raw.

    python3 src/ingest/validate_manifest.py                 # check everything
    python3 src/ingest/validate_manifest.py --fill-hashes   # record sha256 + download date for new files
    python3 src/ingest/validate_manifest.py --match-orphans [--apply]   # map downloads onto manifest paths
    python3 src/ingest/validate_manifest.py --strict        # warnings and pending rows also fail (use in CI)

Row states
    OK       file present, all checks pass
    PENDING  file not downloaded yet (fine while you are collecting documents)
    WARN     file present but something is worth fixing (mirror host, missing hash, ...)
    ERROR    manifest or file is inconsistent (bad hash, not a real PDF, duplicate id, ...)

Exit codes: 0 = no errors, 1 = errors (or warnings/pending with --strict), 2 = manifest unreadable.
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]

COLUMNS = [
    "doc_id", "category", "insurer", "plan", "uin", "doc_type", #"version_or_date",
    "source_url", "host_type", "downloaded_on", "sha256", "local_path", "notes",
]
# Needed on every row, even before the file is downloaded.
ALWAYS_REQUIRED = ["doc_id", "category", "insurer", "doc_type", "local_path"]
# Needed once the file exists: you must be able to say where it came from.
REQUIRED_WHEN_PRESENT = ["source_url", "host_type"]

CATEGORIES = {"regulatory", "policies"}
# insurer = insurer's own domain; regulator = IRDAI / government / statutory body; mirror = anything else
HOST_TYPES = {"insurer", "regulator", "mirror"}
DOC_TYPES = {"policy-wording", "cis", "prospectus", "regulation", "master-circular", "rules"}

DOC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
UIN_RE = re.compile(r"^[A-Z]{5,8}\d{4,6}V\d{6}$")  # e.g. NBHHLIP23169V012223
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.pdf$")
NO_UIN = {"", "-", "n/a", "na"}  # regulations have no UIN: blank is the convention, '-' is tolerated
MIN_PDF_BYTES = 20 * 1024


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def looks_like_pdf(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(5) == b"%PDF-"


@dataclass
class RowReport:
    line: int
    doc_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    pending: bool = False
    path: Path | None = None
    computed_sha: str | None = None  # set only when the file is a valid PDF

    @property
    def status(self) -> str:
        if self.errors:
            return "ERROR"
        if self.pending:
            return "PENDING"
        if self.warnings:
            return "WARN"
        return "OK"


def check_row(row: dict, line: int, raw_dir: Path) -> RowReport:
    g = lambda k: (row.get(k) or "").strip()  # noqa: E731
    rep = RowReport(line=line, doc_id=g("doc_id") or f"<line {line}>")

    if None in row:
        rep.errors.append("row has more fields than the header (unquoted comma in a value?)")

    for col in ALWAYS_REQUIRED:
        if not g(col):
            rep.errors.append(f"missing required field '{col}'")

    if g("doc_id") and not DOC_ID_RE.match(g("doc_id")):
        rep.errors.append("doc_id must be lowercase letters, digits and hyphens")
    if g("category") and g("category") not in CATEGORIES:
        rep.errors.append(f"category '{g('category')}' not in {sorted(CATEGORIES)}")
    if g("doc_type") and g("doc_type") not in DOC_TYPES:
        rep.errors.append(f"doc_type '{g('doc_type')}' not in {sorted(DOC_TYPES)}")
    if g("host_type") and g("host_type") not in HOST_TYPES:
        rep.errors.append(f"host_type '{g('host_type')}' not in {sorted(HOST_TYPES)}")

    if g("downloaded_on"):
        try:
            d = datetime.strptime(g("downloaded_on"), "%Y-%m-%d").date()
            if d > date.today():
                rep.errors.append("downloaded_on is in the future")
        except ValueError:
            rep.errors.append("downloaded_on must be YYYY-MM-DD")

    if g("sha256") and not SHA_RE.match(g("sha256")):
        rep.errors.append("sha256 must be 64 lowercase hex characters")

    # UIN applies to insurance products only; regulations have a reference number instead (put it in notes).
    uin = "" if g("uin").lower() in NO_UIN else g("uin")
    if g("category") == "policies" and not uin:
        rep.warnings.append("policy row has no UIN (read it from page 1 of the PDF)")
    if uin and not UIN_RE.match(uin):
        rep.warnings.append(f"UIN '{uin}' does not look like an IRDAI UIN")

    # ---- path checks -------------------------------------------------
    local = g("local_path")
    if not local:
        return rep
    candidate = (raw_dir / local).resolve()
    if raw_dir.resolve() not in candidate.parents:
        rep.errors.append("local_path escapes data/raw/")
        return rep
    rep.path = candidate

    if candidate.suffix.lower() != ".pdf":
        rep.errors.append("local_path must point to a .pdf file")
    elif not FILENAME_RE.match(candidate.name):
        rep.warnings.append("filename has spaces or special characters; fine for this code, "
                            "but it breaks shell scripts / Docker COPY, so consider renaming")

    parts = Path(local).parts
    if g("category") in CATEGORIES and parts and parts[0] != g("category"):
        rep.errors.append(f"local_path should start with '{g('category')}/'")
    if g("category") == "policies" and g("insurer"):
        if len(parts) < 3 or parts[1] != slugify(g("insurer")):
            rep.warnings.append(f"expected folder policies/{slugify(g('insurer'))}/")

    # ---- file checks -------------------------------------------------
    if not candidate.is_file():
        rep.pending = True
        return rep

    for col in REQUIRED_WHEN_PRESENT:
        if not g(col):
            rep.errors.append(f"file is present but '{col}' is empty (record where it came from)")

    if not looks_like_pdf(candidate):
        rep.errors.append("file does not start with %PDF- (saved an HTML error page or login wall?)")
        return rep
    size = candidate.stat().st_size
    if size < MIN_PDF_BYTES:
        rep.warnings.append(f"file is only {size} bytes; check that it is the full document")

    rep.computed_sha = sha256_of(candidate)
    recorded = g("sha256").lower()
    if not recorded:
        rep.warnings.append("sha256 not recorded (run with --fill-hashes)")
    elif SHA_RE.match(recorded) and recorded != rep.computed_sha:
        rep.errors.append("sha256 mismatch: file changed since it was recorded")

    if not g("downloaded_on"):
        rep.warnings.append("downloaded_on not recorded (run with --fill-hashes)")
    if g("host_type") == "mirror":
        rep.warnings.append("host_type is 'mirror': replace with the insurer/regulator copy if you can")
    return rep


def collect(rows: list[dict], raw_dir: Path) -> tuple[list[RowReport], list[Path]]:
    """Check every row, run the cross-row checks, and find PDFs the manifest does not list."""
    reports = [check_row(row, i, raw_dir) for i, row in enumerate(rows, start=2)]

    by_id: dict[str, list[RowReport]] = defaultdict(list)
    by_path: dict[Path, list[RowReport]] = defaultdict(list)
    by_sha: dict[str, list[RowReport]] = defaultdict(list)
    for rep in reports:
        by_id[rep.doc_id].append(rep)
        if rep.path:
            by_path[rep.path].append(rep)
        if rep.computed_sha:
            by_sha[rep.computed_sha].append(rep)
    for doc_id, group in by_id.items():
        if len(group) > 1:
            for rep in group:
                rep.errors.append(f"duplicate doc_id '{doc_id}' (lines {[r.line for r in group]})")
    for group in by_path.values():
        if len(group) > 1:
            for rep in group:
                rep.errors.append(f"local_path shared by several rows (lines {[r.line for r in group]})")
    for group in by_sha.values():
        ids = {r.doc_id for r in group}
        if len(ids) > 1:
            for rep in group:
                rep.warnings.append(f"identical file content under several doc_ids: {sorted(ids)}")

    known = {rep.path for rep in reports if rep.path}
    orphans = sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf" and p.resolve() not in known
    )
    return reports, orphans


def _key(name: str) -> str:
    """Loose filename key: ignores '.pdf', a browser '(1)' suffix, case and punctuation."""
    name = re.sub(r"\.pdf$", "", name.strip(), flags=re.I)
    name = re.sub(r"\s*\(\d+\)$", "", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def match_orphans(rows, reports, orphans, raw_dir: Path, apply: bool):
    """Pair unlisted PDFs with PENDING rows whose source_url ends in the same filename.

    Dry run by default; with apply=True the files are moved to the row's local_path.
    Only 1:1 matches are touched. Ambiguous or unmatched files are listed for manual handling
    (e.g. several mirror URLs that all end in 'policy.pdf').
    """
    rows_by_key: dict[str, list[RowReport]] = defaultdict(list)
    for row, rep in zip(rows, reports):
        url = (row.get("source_url") or "").strip()
        if rep.pending and rep.path and url:
            rows_by_key[_key(unquote(Path(urlparse(url).path).name))].append(rep)
    orphans_by_key: dict[str, list[Path]] = defaultdict(list)
    for p in orphans:
        orphans_by_key[_key(p.name)].append(p)

    raw_resolved = raw_dir.resolve()
    print("== match-orphans (%s) ==" % ("APPLYING" if apply else "dry run; add --apply to move files"))
    moved = 0
    for key, files in sorted(orphans_by_key.items()):
        matches = rows_by_key.get(key, [])
        shown = files[0].resolve().relative_to(raw_resolved)
        if len(files) == 1 and len(matches) == 1:
            src, dst = files[0], matches[0].path
            print(f"  {shown}  ->  {dst.relative_to(raw_resolved)}   [{matches[0].doc_id}]")
            if apply:
                if dst.exists():
                    print("     skipped: destination already exists")
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                moved += 1
        elif not matches:
            print(f"  {shown}: no pending row has this filename in its source_url")
        else:
            ids = [m.doc_id for m in matches]
            print(f"  {shown}: ambiguous ({len(files)} file(s) vs rows {ids}); move it by hand")
    print()
    if apply and moved:
        return collect(rows, raw_dir)
    return reports, orphans


def write_manifest(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    ap.add_argument("--manifest", type=Path, default=None, help="default: <raw-dir>/sources.csv")
    ap.add_argument("--fill-hashes", action="store_true",
                    help="write sha256 (and downloaded_on from file mtime) for files that have none")
    ap.add_argument("--match-orphans", action="store_true",
                    help="propose moving unlisted PDFs onto pending rows with the same filename in source_url")
    ap.add_argument("--apply", action="store_true", help="with --match-orphans: actually move the files")
    ap.add_argument("--strict", action="store_true", help="treat warnings and pending rows as failures")
    args = ap.parse_args(argv)

    raw_dir: Path = args.raw_dir
    manifest: Path = args.manifest or raw_dir / "sources.csv"
    if not manifest.is_file():
        print(f"Manifest not found: {manifest}", file=sys.stderr)
        return 2

    with manifest.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    missing_cols = [c for c in COLUMNS if c not in fieldnames]
    if missing_cols:
        print(f"Manifest is missing columns: {missing_cols}", file=sys.stderr)
        return 2
    extra_cols = [c for c in fieldnames if c not in COLUMNS]

    reports, orphans = collect(rows, raw_dir)
    if args.match_orphans:
        reports, orphans = match_orphans(rows, reports, orphans, raw_dir, apply=args.apply)

    # ---- optional write-back ----------------------------------------
    filled = 0
    if args.fill_hashes:
        for row, rep in zip(rows, reports):
            if rep.computed_sha is None or rep.errors:
                continue
            changed = False
            if not (row.get("sha256") or "").strip():
                row["sha256"] = rep.computed_sha
                changed = True
            if not (row.get("downloaded_on") or "").strip() and rep.path:
                row["downloaded_on"] = date.fromtimestamp(rep.path.stat().st_mtime).isoformat()
                changed = True
            filled += changed
        if filled:
            write_manifest(manifest, fieldnames, rows)

    # ---- report -------------------------------------------------------
    counts: dict[str, int] = defaultdict(int)
    raw_resolved = raw_dir.resolve()
    for rep in reports:
        counts[rep.status] += 1
        if rep.status == "OK":
            print(f"[OK]      {rep.doc_id}")
            continue
        print(f"[{rep.status:<7}] {rep.doc_id}  (line {rep.line})")
        if rep.pending and not rep.errors and rep.path:
            print(f"            not downloaded yet: {rep.path.relative_to(raw_resolved)}")
        for msg in rep.errors:
            print(f"            error:   {msg}")
        for msg in rep.warnings:
            print(f"            warning: {msg}")

    if extra_cols:
        print(f"\nNote: ignoring extra columns {extra_cols}")
    for p in orphans:
        print(f"[ORPHAN]  {p.resolve().relative_to(raw_resolved)}  is not listed in the manifest")
    if orphans and not args.match_orphans:
        print("          (downloads saved under their original names? try --match-orphans)")

    total = len(reports)
    mirrors = sum(1 for r in rows if (r.get("host_type") or "").strip() == "mirror")
    print(
        f"\n{total} rows | {total - counts['PENDING']} on disk | OK {counts['OK']} | "
        f"PENDING {counts['PENDING']} | WARN {counts['WARN']} | ERROR {counts['ERROR']} | "
        f"orphans {len(orphans)} | mirror-hosted {mirrors}"
    )
    if filled:
        print(f"--fill-hashes: updated {filled} row(s) in {manifest}")

    failed = counts["ERROR"] > 0 or bool(orphans)
    if args.strict:
        failed = failed or counts["WARN"] > 0 or counts["PENDING"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())