#!/usr/bin/env python3
"""Read flagged answers by hand: for each id, print the question, the model's answer, the reference, and every excerpt the model was
shown (marked CITED or not), then say whether the flagged number is grounded in the cited excerpts, in any shown excerpt, or in none.

    python src/rag/show_grounding_case.py --ids q140 q253 --answers data/eval/answers/dev_v6_gold_p2.jsonl \
        --contexts data/eval/contexts/dev_v6_top5.jsonl --golden data/eval/golden_set.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
import grounding as GR  # noqa: E402


def case(rec, done, ref, context="gold"):
    """Everything needed to judge one flagged answer. Returns a dict (printing is separate so it can be tested)."""
    shown_ids = done["shown"]
    pool = {c["chunk_id"]: c for c in rec["retrieved"] + rec["gold_context"]}
    shown = [pool[i] for i in shown_ids if i in pool]
    cites = set(done["parsed"].get("citations") or [])
    cited = [c for n, c in enumerate(shown, 1) if n in cites]
    ans = done["parsed"].get("answer") or ""
    names = {v for c in pool.values() for v in (c.get("plan"), c.get("insurer")) if v}
    return {"id": rec["id"], "question": rec["question"], "answer": ans, "cites": sorted(cites), "reference": ref,
            "shown": [(n, c, n in cites) for n, c in enumerate(shown, 1)],
            "flag_cited": GR.ungrounded(ans, [c["text"] for c in cited], rec["question"], ignore=names),
            "flag_shown": GR.ungrounded(ans, [c["text"] for c in shown], rec["question"], ignore=names)}


def verdict(c):
    if not c["flag_cited"]:
        return "grounded in the cited excerpts (no flag)"
    if not c["flag_shown"]:
        return ("the number IS in an excerpt the model was shown but did not cite: citation slip, not an invented figure "
                f"(flagged against cited only: {c['flag_cited']})")
    return f"NOT in any excerpt shown: {c['flag_shown']}. Read the text below to decide if the model invented it or the check missed a format."


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--width", type=int, default=110)
    a = ap.parse_args(argv)
    _, recs = G.load_contexts(a.contexts)
    by_id = {r["id"]: r for r in recs}
    _, done = G.load_answers(a.answers)
    ref = {}
    for line in open(a.golden, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            ref[d["id"]] = d.get("reference_answer", "")
    for i in a.ids:
        if i not in by_id or i not in done:
            print(f"\n{i}: not in the contexts or answers file")
            continue
        c = case(by_id[i], done[i], ref.get(i, ""))
        w = lambda s: textwrap.fill(s, a.width, subsequent_indent="    ")  # noqa: E731
        print("=" * a.width)
        print(w(f"{i}  QUESTION: {c['question']}"))
        print(w(f"MODEL ANSWER (cites {c['cites']}): {c['answer']}"))
        print(w(f"REFERENCE: {c['reference']}"))
        print(f"VERDICT: {verdict(c)}")
        for n, ch, was_cited in c["shown"]:
            print(f"\n  [{n}] {'CITED' if was_cited else 'not cited'}  {ch['chunk_id']}")
            print(textwrap.indent(textwrap.fill(ch["text"], a.width - 4), "    "))


if __name__ == "__main__":
    main()