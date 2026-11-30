#!/usr/bin/env python3
"""Match downloaded PDFs to rows in sources.csv, give them their standard names, record hashes.

You can save files under whatever name your browser gave them. This script finds each file by
comparing its name with the last part of the row's source_url, then moves it to the row's
standard local_path. The original filename is kept in the manifest (column original_filename),
so nothing is lost: source_url + original_filename + sha256 is enough to reproduce the corpus.

    python src/ingest/adopt_downloads.py                         # dry run: shows what would happen
    python src/ingest/adopt_downloads.py --apply                 # do it
    python src/ingest/adopt_downloads.py --source-dir ~/Downloads --apply     # copy in from Downloads
    python src/ingest/adopt_downloads.py --assign "policies/star-health/policy.pdf=star-assure-pw" --apply

Use --assign when several rows share a filename (the Care/Star mirror files are all 'policy.pdf').
If a row's local_path has an invalid name (spaces, brackets, missing UIN), it is regenerated:
    policies    -> policies/<insurer>/<plan>_<UIN>_<doc_type>.pdf
    regulatory  -> regulatory/<doc_id>.pdf
Rows whose local_path is already valid keep it. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_manifest import (  # noqa: E402
    REPO_ROOT, clean_uin, looks_like_pdf, path_issues, sha256_of, slugify, write_manifest,
)


def norm_name(name: str) -> str:
    return re.sub(r"\s+", " ", unquote(name)).strip().lower()


def strip_browser_dup(name: str) -> str:
    """'report (1).pdf' -> 'report.pdf' (browsers add this when a name already exists)."""
    return re.sub(r" \(\d+\)(?=\.pdf$)", "", name)


def url_basename(url: str) -> str:
    return norm_name(Path(unquote(urlparse(url).path)).name)


def plan_slug(plan: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", plan.lower()).strip("-.")


def canonical_path(row: dict) -> str:
    cat = (row.get("category") or "").strip()
    if cat == "policies":
        parts = [plan_slug(row.get("plan") or ""), clean_uin(row.get("uin") or ""), (row.get("doc_type") or "").strip()]
        return f"policies/{slugify(row.get('insurer') or 'unknown')}/{'_'.join(p for p in parts if p)}.pdf"
    return f"regulatory/{(row.get('doc_id') or '').strip()}.pdf"


def target_for(row: dict) -> str:
    """Keep the current local_path if it is clean, otherwise regenerate it."""
    local = (row.get("local_path") or "").strip()
    if local:
        errs, warns = path_issues((row.get("category") or "").strip(), (row.get("insurer") or "").strip(),
                                  clean_uin(row.get("uin") or ""), local)
        if not errs and not warns:
            return local
    return canonical_path(row)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--source-dir", action="append", default=[], type=Path,
                    help="extra folder to look for downloads in (files are copied, not moved). Repeatable")
    ap.add_argument("--assign", action="append", default=[], metavar="PATH=DOC_ID",
                    help="force a file onto a row when names are ambiguous. Repeatable")
    ap.add_argument("--apply", action="store_true", help="actually rename/copy files and update the manifest")
    args = ap.parse_args(argv)

    raw = args.raw_dir.resolve()
    manifest = args.manifest or raw / "sources.csv"
    if not manifest.is_file():
        print(f"Manifest not found: {manifest}", file=sys.stderr)
        return 2
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if "original_filename" not in fieldnames:
        fieldnames.append("original_filename")

    def inside_raw(p: Path) -> bool:
        return raw == p or raw in p.parents

    def show(p: Path) -> str:
        return str(p.relative_to(raw)) if inside_raw(p) else str(p)

    ids = {(r.get("doc_id") or "").strip(): i for i, r in enumerate(rows)}
    assigned: dict[int, Path] = {}  # row index -> file currently holding that row's document

    # 1. files already sitting at a row's current local_path
    for i, r in enumerate(rows):
        local = (r.get("local_path") or "").strip()
        if local:
            cur = (raw / local).resolve()
            if inside_raw(cur) and cur.is_file():
                assigned[i] = cur

    # 2. candidate downloads: every PDF in the scan folders that no row owns yet
    owned = set(assigned.values())
    candidates: list[Path] = []
    for base in [raw] + [d.expanduser().resolve() for d in args.source_dir]:
        for p in sorted(base.rglob("*")):
            rp = p.resolve()
            if p.is_file() and p.suffix.lower() == ".pdf" and rp not in owned and rp not in candidates:
                candidates.append(rp)

    notes: list[str] = []
    problems = 0

    # 3. explicit --assign
    for spec in args.assign:
        path_s, _, doc_id = spec.rpartition("=")
        p = Path(path_s).expanduser()
        p = (p if p.is_absolute() else (Path.cwd() / p if (Path.cwd() / p).exists() else raw / p)).resolve()
        if not p.is_file():
            print(f"--assign: file not found: {path_s}", file=sys.stderr)
            return 2
        if doc_id not in ids:
            print(f"--assign: unknown doc_id '{doc_id}'", file=sys.stderr)
            return 2
        if ids[doc_id] in assigned and assigned[ids[doc_id]] != p:
            notes.append(f"CONFLICT  {doc_id} already has {show(assigned[ids[doc_id]])}; ignoring --assign {path_s}")
            problems += 1
            continue
        assigned[ids[doc_id]] = p
        if p in candidates:
            candidates.remove(p)

    # 4. match remaining candidates by URL basename
    by_name: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        url = (r.get("source_url") or "").strip()
        if url:
            by_name.setdefault(url_basename(url), []).append(i)

    def sort_key(p: Path):
        n = norm_name(p.name)
        return (n != strip_browser_dup(n), n)  # originals before "name (1).pdf" copies

    for p in sorted(candidates, key=sort_key):
        n = norm_name(p.name)
        hits = by_name.get(n) or by_name.get(strip_browser_dup(n)) or []
        if len(hits) > 1:  # try to disambiguate by the folder the file was put in
            same_folder = [i for i in hits if p.parent.name == slugify(rows[i].get("insurer") or "")]
            hits = same_folder if len(same_folder) >= 1 else hits
        free = [i for i in hits if i not in assigned]
        if not hits:
            notes.append(f"UNMATCHED {show(p)}  (no source_url ends with this filename)")
        elif len(hits) > 1 and len(free) != 1:
            docs = ", ".join(rows[i]["doc_id"] for i in hits)
            notes.append(f"AMBIGUOUS {show(p)}  fits several rows: {docs}\n"
                         f"          use: --assign \"{show(p)}=<doc_id>\"")
            problems += 1
        elif not free:
            notes.append(f"DUPLICATE {show(p)}  (row '{rows[hits[0]]['doc_id']}' already has {show(assigned[hits[0]])})")
        else:
            assigned[free[0]] = p

    # 5. build the plan
    actions: list[tuple] = []  # (idx, src or None, target_rel, kind)
    for i, r in enumerate(rows):
        target_rel = target_for(r)
        cur_rel = (r.get("local_path") or "").strip()
        src = assigned.get(i)
        if src is None:
            if cur_rel != target_rel:
                actions.append((i, None, target_rel, "REPATH"))
            continue
        if not looks_like_pdf(src):
            notes.append(f"NOT A PDF {show(src)}  (HTML error page or login wall?) - skipped")
            problems += 1
            continue
        target = (raw / target_rel).resolve()
        if src == target:
            if cur_rel != target_rel:
                actions.append((i, src, target_rel, "REPATH"))
            continue
        if target.exists():
            notes.append(f"CONFLICT  {show(target)} already exists; not overwriting {show(src)}")
            problems += 1
            continue
        actions.append((i, src, target_rel, "MOVE" if inside_raw(src) else "COPY"))

    # 6. report / apply
    if not actions and not notes:
        print("Nothing to do: every file already matches the manifest.")
        return 0
    for i, src, target_rel, kind in actions:
        doc = rows[i]["doc_id"]
        if src is None:
            print(f"{kind:<6} {doc}: local_path -> {target_rel}   (no file yet)")
        else:
            print(f"{kind:<6} {show(src)}\n   ->  {target_rel}   [{doc}]")
    for n in notes:
        print(n)

    if not args.apply:
        print(f"\nDry run: {len(actions)} change(s) planned. Re-run with --apply to perform them.")
        return 1 if problems else 0

    done = 0
    for i, src, target_rel, kind in actions:
        r = rows[i]
        if src is not None:
            target = raw / target_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            (shutil.move if kind == "MOVE" else shutil.copy2)(str(src), str(target))
            if not (r.get("original_filename") or "").strip() and src.name != target.name:
                r["original_filename"] = src.name
            if not (r.get("sha256") or "").strip():
                r["sha256"] = sha256_of(target)
            if not (r.get("downloaded_on") or "").strip():
                r["downloaded_on"] = date.fromtimestamp(target.stat().st_mtime).isoformat()
        r["local_path"] = target_rel
        done += 1
    write_manifest(manifest, fieldnames, rows)
    print(f"\nApplied {done} change(s); manifest updated. Now run: python src/ingest/validate_manifest.py")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())