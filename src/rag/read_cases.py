#!/usr/bin/env python3
"""Read a few questions by hand, both models side by side: question, reference, each model's answer with the judge's grade and reason,
and the excerpts the SECOND model cited (so you can see whether its answer is supported).

    python src/rag/read_cases.py --ids q131 q152 q388 --contexts data/eval/contexts/dev_v6_top5.jsonl \
        --golden data/eval/golden_set.jsonl \
        --answers-a data/eval/answers/dev_v6_gold_rerun.jsonl  --judged-a data/eval/judge/sample60_gold_lite.jsonl \
        --answers-b data/eval/answers/dev_v6_gold_ghelium.jsonl --judged-b data/eval/judge/sample60_gold_ghelium.jsonl

Nothing is called or changed: it only prints what is already in your files.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402
from judge_answers import load_judged  # noqa: E402


def side(rec, done, judged):
    """One model's answer for one question: {state, answer, cites, grade, faithful, reason, cited}. state is
    'missing' | 'abstained' | 'unparseable' | 'answered'."""
    if done is None:
        return {"state": "missing", "cited": []}
    p = done["parsed"]
    pool = {c["chunk_id"]: c for c in rec["retrieved"] + rec["gold_context"]}
    shown = [pool[i] for i in done["shown"] if i in pool]
    cites = list(p.get("citations") or [])
    cited = [(n, shown[n - 1]) for n in cites if 1 <= n <= len(shown)]
    j = judged.get(rec["id"]) or {}
    state = "abstained" if p.get("abstain") else ("answered" if p.get("parse_ok") else "unparseable")
    return {"state": state, "answer": p.get("answer") or "", "cites": cites, "cited": cited,
            "grade": j.get("correct") if j.get("ok") else None, "faithful": j.get("faithful") if j.get("ok") else None,
            "reason": j.get("reason", "") if j.get("ok") else ""}


def show(i, rec, ref, a, b, width=110):
    w = lambda s: textwrap.fill(s, width, subsequent_indent="    ")  # noqa: E731
    out = ["=" * width, w(f"{i}  [{rec['type']}, {rec['language']}]  QUESTION: {rec['question']}"), w(f"REFERENCE: {ref}")]
    for name, s in (("A", a), ("B", b)):
        out.append("")
        if s["state"] in ("missing", "abstained", "unparseable"):
            out.append(f"MODEL {name}: {s['state']}")
            continue
        g = f"judge: {s['grade']}, faithful={s['faithful']}" if s["grade"] else "judge: (not judged)"
        out.append(w(f"MODEL {name} ({g}; cites {s['cites']}): {s['answer']}"))
        if s["reason"]:
            out.append(w(f"   judge's reason: {s['reason']}"))
    out.append("\nEXCERPTS MODEL B CITED:")
    for n, c in b.get("cited", []):
        out.append(f"  [{n}] {c['chunk_id']}")
        out.append(textwrap.indent(textwrap.fill(c["text"], width - 4), "    "))
    if not b.get("cited"):
        out.append("  (none)")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    for k in ("answers-a", "judged-a", "answers-b", "judged-b"):
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--width", type=int, default=110)
    a = ap.parse_args(argv)
    for name in ("contexts", "golden", "answers_a", "judged_a", "answers_b", "judged_b"):
        if not getattr(a, name).exists():
            raise SystemExit(f"file not found: {getattr(a, name)}")
    _, recs = G.load_contexts(a.contexts)
    by_id = {r["id"]: r for r in recs}
    _, A = G.load_answers(a.answers_a)
    _, B = G.load_answers(a.answers_b)
    _, JA = load_judged(a.judged_a)
    _, JB = load_judged(a.judged_b)
    ref = {}
    for line in open(a.golden, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            ref[d["id"]] = d.get("reference_answer", "")
    for i in a.ids:
        if i not in by_id:
            print(f"\n{i}: not in the contexts file")
            continue
        r = by_id[i]
        print(show(i, r, ref.get(i, ""), side(r, A.get(i), JA), side(r, B.get(i), JB), a.width))


if __name__ == "__main__":
    main()