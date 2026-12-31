#!/usr/bin/env python3
"""Pick answers for you to label by hand, and write them as a CSV you can fill in (Excel / Google Sheets / Numbers).

    python src/rag/make_label_sheet.py --answers data/eval/answers/dev_v1_retrieved.jsonl \
        --contexts data/eval/contexts/dev_top5.jsonl --golden data/eval/golden_set.jsonl --n 30 --out data/eval/labels/dev_v1_to_label.csv

Which answers: only answers that need judging, i.e. an answerable question that the model answered (not abstained). Abstentions
need no judge: abstaining on an answerable question is a miss, abstaining on a trap question is right; both are counted by code.
The 30 are chosen by a fixed seed, round-robin across (language, question type) groups so English and Hinglish and every
question type appear, and WITHOUT looking at any judge output. The selection is deterministic: same inputs, same 30.

You fill in two columns per row:
  human_correct   correct | partial | wrong        (does the answer say what the reference answer says?)
  human_faithful  yes | no                         (is every claim in the answer supported by the cited excerpts shown?)
Rules for you are in the first row of the README section "Judge", and repeated in the sheet's `rubric` column header row.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_answers as G  # noqa: E402

COLUMNS = ["id", "type", "language", "question", "reference_answer", "model_answer", "cited_excerpts",
           "human_correct", "human_faithful", "notes"]


def judgeable(contexts_path, answers_path, golden_path):
    """Return [{id,type,language,question,reference,answer,cited:[chunk records]}] for answered, answerable questions."""
    _, recs = G.load_contexts(contexts_path)
    _, done = G.load_answers(answers_path)
    ref = {json.loads(l)["id"]: json.loads(l) for l in open(golden_path, encoding="utf-8") if l.strip()}
    out = []
    for r in recs:
        d = done.get(r["id"])
        if not d or not r["gold_chunks"] or not d["parsed"]["parse_ok"] or d["parsed"]["abstain"]:
            continue
        pool = {c["chunk_id"]: c for c in r["retrieved"] + r["gold_context"]}
        cited = [pool[d["shown"][n - 1]] for n in d["parsed"]["citations"]]
        out.append({"id": r["id"], "type": r["type"], "language": r["language"], "question": r["question"],
                    "reference": ref[r["id"]]["reference_answer"], "answer": d["parsed"]["answer"], "cited": cited})
    return out


def pick(items, n, seed=7):
    groups = defaultdict(list)
    for it in items:
        groups[(it["language"], it["type"])].append(it)
    rng = random.Random(seed)
    for k in groups:
        rng.shuffle(groups[k])
    keys, chosen = sorted(groups), []
    while len(chosen) < min(n, len(items)):
        for k in keys:
            if groups[k] and len(chosen) < n:
                chosen.append(groups[k].pop())
    return sorted(chosen, key=lambda x: x["id"])


def excerpt_head(c):
    """The header line the ANSWERER saw above an excerpt (insurer and plan | clause | title | page); same fields and order as generate_answers.format_context."""
    return " | ".join(x for x in [
        f"{c.get('insurer') or ''} {c.get('plan') or ''}".strip(),
        f"clause {c['clause_number']}" if c.get("clause_number") else "",
        c.get("clause_title") or "",
        f"page {c['page_start']}" if c.get("page_start") else ""] if x)


def cited_text(cited, header=False):
    """The cited excerpts as text. header=False (default, used by the label sheet and judge v1) is unchanged: id, clause number, title. header=True (judge v2)
    shows the header the answerer saw, so a judge can see which insurer and plan an excerpt belongs to."""
    if header:
        return "\n\n".join(f"[{c['chunk_id']}] {excerpt_head(c)}\n{c['text']}" for c in cited)
    return "\n\n".join(f"[{c['chunk_id']}] {c.get('clause_number') or ''} {c.get('clause_title') or ''}\n{c['text']}" for c in cited)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite your labels. Move it or pick another --out.")
    chosen = pick(judgeable(a.contexts, a.answers, a.golden), a.n, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for it in chosen:
            w.writerow([it["id"], it["type"], it["language"], it["question"], it["reference"], it["answer"],
                        cited_text(it["cited"]), "", "", ""])
    langs = defaultdict(int)
    for it in chosen:
        langs[it["language"]] += 1
    print(f"wrote {len(chosen)} rows to {a.out}  ({dict(langs)})")


if __name__ == "__main__":
    main()