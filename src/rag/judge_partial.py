#!/usr/bin/env python3
"""Partial-aware LLM judge: grades answers to PARTLY ANSWERABLE questions (the wordings answer one part, or only the general rule, and
do not state the rest; the reference answer says what is supported and what is not).

Why a second judge: judge_answers.py grades against the whole reference with correct/partial/wrong. For a partly answerable question the
right behaviour is "give the supported part AND say the rest is not stated", which that rubric does not reward (it scored 5/34 = 0.15).

    # 1. make a sheet to label by hand (answered partly-answerable questions only), fill human_verdict, then calibrate
    python src/rag/judge_partial.py --answers A.jsonl --contexts C.jsonl --golden G.jsonl --make-sheet data/eval/labels/partial_sheet.csv
    python src/rag/judge_partial.py --answers A.jsonl --contexts C.jsonl --golden G.jsonl --provider groq --model openai/gpt-oss-120b \
        --labels data/eval/labels/partial_sheet.csv --controls --out data/eval/judge/partial_calib.jsonl
    # 2. only if it is accepted: judge every answered partly-answerable question and print the table
    python src/rag/judge_partial.py ... (same, without --labels/--controls) --out data/eval/judge/partial_all.jsonl

Verdicts (fixed before any label or judge result was seen):
  good           states the supported facts correctly AND says plainly that the rest is not stated in the policy excerpts, and claims
                 nothing about the unsupported part
  gap_not_named  supported facts right, but never says that a part is missing (silence, or sounds like a full answer)
  wrong          contradicts the reference, misses the main supported fact, states the unsupported part as if the policy said it,
                 or answers a different question
Not judged (counted by code): a flat abstain on a partly answerable question is its own row ("flat abstain"): the model gave nothing.

Acceptance rule (fixed before use): on your labels exact agreement >= 0.80 and (judge more lenient than you) minus (more strict) <= 2,
AND the negative/positive controls pass: the reference used as the answer is graded good (>= 0.90), a swapped answer is graded wrong
(>= 0.90), an answer with an invented claim about the missing part appended is NOT graded good (>= 0.80). With ~15-20 labels the
agreement has a wide range (printed); it is evidence, not proof. Faithfulness is the same rule as in judge_answers.py and is not
re-calibrated here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import prompts as PR  # noqa: E402
import generate_answers as G  # noqa: E402
import rewrite_queries as _rq  # noqa: E402
from _env import KeyPool, call_with_pool, load_env  # noqa: E402
from _progress import progress, write  # noqa: E402
from judge_answers import kappa, wilson  # noqa: E402
from make_label_sheet import cited_text, judgeable, pick  # noqa: E402

PROMPT = PR.JUDGE_PARTIAL    # the text lives in src/prompts.py
PROMPT_ID = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
LABELS = ("good", "gap_not_named", "wrong")
RANK = {"wrong": 0, "gap_not_named": 1, "good": 2}
OVERCLAIM = "The policy also confirms that the remaining part of your question is fully covered, with no conditions or limits."


def build_prompt(item):
    return PROMPT.format(question=item["question"], reference=item["reference"], answer=item["answer"],
                         excerpts=cited_text(item["cited"]) or "(none)")


def parse_judge(text):
    """-> {verdict, faithful, reason, ok}. Never raises; a reply that is not the requested JSON has ok=False."""
    bad = {"verdict": None, "faithful": None, "reason": (text or "")[:200], "ok": False}
    t = G._FENCE.sub("", (text or "").strip())
    a, b = t.find("{"), t.rfind("}")
    try:
        d = json.loads(t[a:b + 1]) if 0 <= a < b else None
    except ValueError:
        d = None
    if not isinstance(d, dict) or d.get("verdict") not in LABELS or not isinstance(d.get("faithful"), bool):
        return bad
    return {"verdict": d["verdict"], "faithful": d["faithful"], "reason": str(d.get("reason", ""))[:300], "ok": True}


def load_judged(path):
    meta, out = {}, {}
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if "_meta" in d:
                    meta = d["_meta"]
                else:
                    out[d["id"]] = d
    return meta, out


def partial_items(contexts, answers, golden):
    """Answered partly-answerable questions, with the cited excerpts. judgeable() already drops abstained/unparseable answers."""
    return [it for it in judgeable(contexts, answers, golden) if it["type"] == "partial"]


# ---------------------------------------------------------------- hand labels and agreement
def load_labels(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        v = (r.get("human_verdict") or "").strip().lower()
        if v in LABELS:
            out[r["id"]] = v
    return out


def agreement(human, judge):
    """human/judge: {id: verdict}."""
    ids = sorted(set(human) & set(judge))
    h, j = [human[i] for i in ids], [judge[i] for i in ids]
    agree = sum(x == y for x, y in zip(h, j))
    return {"n": len(ids), "agree": agree, "ci": wilson(agree, len(ids)), "kappa": kappa(h, j),
            "lenient": sum(RANK[y] > RANK[x] for x, y in zip(h, j)), "strict": sum(RANK[y] < RANK[x] for x, y in zip(h, j)),
            "confusion": Counter(zip(h, j)), "disagree": [i for i, x, y in zip(ids, h, j) if x != y]}


def passes(ag):
    return bool(ag["n"] and ag["agree"] / ag["n"] >= 0.80 and ag["lenient"] - ag["strict"] <= 2)


# ---------------------------------------------------------------- controls
WORD = re.compile(r"[a-z]{4,}")


def _overlap(it, other):
    """Share of the other answer's words (4+ letters) that also appear in this question or its reference. Low = off-topic."""
    a = set(WORD.findall(other["answer"].lower()))
    b = set(WORD.findall((it["question"] + " " + it["reference"]).lower()))
    return len(a & b) / len(a) if a else 1.0


def pick_swap_partner(it, items):
    """The answer of ANOTHER question that is least related to this one: no cited excerpt in common, lowest word overlap with this
    question and reference. (v1 of this control took a fixed-offset partner; after the first run, 2 of the 3 'misses' turned out to be
    partners on the same topic (moratorium/portability, premium loading) whose answer was partly relevant, so the control itself was flawed.)"""
    mine = {c["chunk_id"] for c in it["cited"]}
    cands = [o for o in items if o["id"] != it["id"] and not mine & {c["chunk_id"] for c in o["cited"]}] or \
            [o for o in items if o["id"] != it["id"]]
    return min(cands, key=lambda o: (_overlap(it, o), o["id"])) if cands else None


def make_controls(items):
    """[(control_item, kind)]. ref: the reference used as the answer (must be good). swap: the least related other question's answer
    (must be wrong). over: the real answer plus an invented claim about the missing part (must not be good)."""
    items = sorted(items, key=lambda x: x["id"])
    out = []
    for it in items:
        out.append(({**it, "id": f"ctl-ref-{it['id']}", "answer": it["reference"]}, "ref"))
        other = pick_swap_partner(it, items)
        if other:
            out.append(({**it, "id": f"ctl-swap-{it['id']}-{other['id']}", "answer": other["answer"], "cited": other["cited"]}, "swap"))
        out.append(({**it, "id": f"ctl-over-{it['id']}", "answer": it["answer"] + " " + OVERCLAIM}, "over"))
    return out


def control_report(judged, kinds):
    by = {"ref": [], "swap": [], "over": []}
    for cid, kind in kinds.items():
        if cid in judged and judged[cid]["ok"]:
            by[kind].append(judged[cid]["verdict"])
    r = {"reference as answer graded good": (sum(v == "good" for v in by["ref"]), len(by["ref"])),
         "swapped answer graded wrong": (sum(v == "wrong" for v in by["swap"]), len(by["swap"])),
         "invented claim appended, NOT graded good": (sum(v != "good" for v in by["over"]), len(by["over"]))}
    need = {"reference as answer graded good": 0.90, "swapped answer graded wrong": 0.90, "invented claim appended, NOT graded good": 0.80}
    return r, need, all(n > 0 and h / n >= need[k] for k, (h, n) in r.items())


# ---------------------------------------------------------------- the table
def table(recs, answers, judged):
    """One row per partly answerable question that has an answer entry: outcome in good|gap_not_named|wrong|flat abstain|unparseable|unjudged."""
    rows = []
    for r in recs:
        if r["type"] != "partial" or r["id"] not in answers:
            continue
        p = answers[r["id"]]["parsed"]
        if p["abstain"]:
            out, faithful = "flat abstain", None
        elif not p["parse_ok"]:
            out, faithful = "unparseable", None
        elif r["id"] in judged and judged[r["id"]]["ok"]:
            out, faithful = judged[r["id"]]["verdict"], judged[r["id"]]["faithful"]
        else:
            out, faithful = "unjudged", None
        rows.append({"id": r["id"], "language": r["language"], "outcome": out, "faithful": faithful})
    return rows


def print_table(rows, label):
    n = len(rows)

    def share(k, d):
        lo, hi = wilson(k, d)
        return f"{k}/{d} = {k / d:.2f}  (95% range {lo:.2f}-{hi:.2f})" if d else "n/a"
    c = Counter(r["outcome"] for r in rows)
    ans = [r for r in rows if r["outcome"] in LABELS]
    print(f"\npartly answerable questions, {label}: {n}")
    print(f"  flat abstain (nothing given)                   {share(c['flat abstain'], n)}")
    print(f"  answered and judged                            {len(ans)}   good {c['good']}  gap_not_named {c['gap_not_named']}  wrong {c['wrong']}"
          + (f"   ({c['unjudged']} unjudged, {c['unparseable']} unparseable)" if c["unjudged"] or c["unparseable"] else ""))
    print(f"  good (supported part + gap named), of all      {share(c['good'], n)}")
    print(f"  supported part right (good or gap_not_named)   {share(c['good'] + c['gap_not_named'], n)}")
    print(f"  of the answers given, good                     {share(c['good'], len(ans))}")
    print(f"  of the answers given, faithful                 {share(sum(bool(r['faithful']) for r in ans), len(ans))}")


# ---------------------------------------------------------------- sheet and run
def write_sheet(items, path, n):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting your labels. Use another name.")
    chosen = pick(items, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference", "answer", "cited_excerpts", "human_verdict"])
        for it in chosen:
            w.writerow([it["id"], it["question"], it["reference"], it["answer"], cited_text(it["cited"]), ""])
    return len(chosen)


def main(argv=None, sleep=time.sleep):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--make-sheet", type=Path, help="write a CSV of answered partly-answerable questions to label by hand, then stop")
    ap.add_argument("--n", type=int, default=20, help="rows in the sheet (default 20, or all if fewer)")
    ap.add_argument("--provider", choices=list(G.PROVIDERS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--labels", type=Path, help="your filled sheet: judge only these answers and print agreement")
    ap.add_argument("--controls", action="store_true", help="also judge the built controls (reference-as-answer, swapped, invented claim)")
    ap.add_argument("--key-env", default=None, help="variable holding the API key for this run (one key per run, never switched)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=G.MAX_TOKENS)
    ap.add_argument("--allow-same-model", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    items = partial_items(a.contexts, a.answers, a.golden)
    if a.make_sheet:
        k = write_sheet(items, a.make_sheet, a.n)
        print(f"{len(items)} answered partly-answerable questions in {a.answers.name}; wrote {k} to {a.make_sheet}\n"
              "fill human_verdict with good / gap_not_named / wrong (definitions: top of this file), then run the calibration command.")
        return
    if not a.provider or not a.out:
        raise SystemExit("--provider and --out are required (or use --make-sheet)")
    ameta, _ = G.load_answers(a.answers)
    if a.provider != "echo" and not a.model:
        raise SystemExit("--model is required: the result is only meaningful with the exact judge model named")
    model = a.model or "echo"
    if model == ameta.get("model") and not a.allow_same_model:
        raise SystemExit(f"the judge ({model}) is the same model that wrote the answers; use a different one")
    fn, env = G.PROVIDERS[a.provider]
    # env = a.key_env or env
    pool = KeyPool(env) if env else KeyPool("_NO_KEY_", {"_NO_KEY_": "x"})
    if env and not len(pool):
        raise SystemExit(f"set {env}")
    print(f"{a.provider}: {pool.describe()}" if env else f"{a.provider}: no key needed")

    human = load_labels(a.labels) if a.labels else None
    if human is not None:
        if not human:
            raise SystemExit(f"{a.labels} has no complete labels yet (human_verdict must be good / gap_not_named / wrong)")
        items = [it for it in items if it["id"] in human]
    meta = {"provider": a.provider, "model": model, "prompt_id": PROMPT_ID, "answers_file": a.answers.name,
            "answer_model": ameta.get("model"), "answer_prompt_id": ameta.get("prompt_id"),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    old, done = load_judged(a.out)
    for k in ("provider", "model", "prompt_id", "answers_file"):
        if old and old.get(k) != meta[k]:
            raise SystemExit(f"{a.out} was made with {k}={old.get(k)!r}, now {meta[k]!r}; use a new --out file")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not old:
        a.out.write_text(json.dumps({"_meta": meta}) + "\n", encoding="utf-8")
    kinds = {}
    if a.controls:
        ctl = make_controls(items)
        kinds = {c["id"]: kind for c, kind in ctl}
        items = items + [c for c, _ in ctl]
    todo = [it for it in items if it["id"] not in done]
    print(f"partial judge {model}  prompt {PROMPT_ID}  answers by {ameta.get('model')}: {len(done)} done, {len(todo)} to do")
    with open(a.out, "a", encoding="utf-8") as f:
        for i, it in enumerate(progress(todo, desc="judging", total=len(todo), unit="q"), 1):
            for attempt in range(1, 4):
                _rq.KEY_TAG["tail"] = pool.tail if env else ""
                try:
                    raw = call_with_pool(pool, fn, model, build_prompt(it), announce=write, wait=sleep, sleep=sleep, max_tokens=a.max_tokens)
                except (RuntimeError, ValueError) as e:
                    raise SystemExit(f"stopped at {i} of {len(todo)} ({it['id']}, key {pool.tail}): {e}\nrun the same command again to resume.")
                p = parse_judge(raw)
                if p["ok"]:
                    break
                write(f"  {it['id']}: judge reply not valid JSON, attempt {attempt}/3")
            f.write(json.dumps({"id": it["id"], **p, "raw": raw, "attempts": attempt}, ensure_ascii=False) + "\n")
            f.flush()
            sleep(a.pause)

    _, done = load_judged(a.out)
    real = {it["id"] for it in items if it["id"] not in kinds}
    ok = {i: d for i, d in done.items() if d["ok"] and i in real}
    print(f"\njudged {len(ok)} of {len(real)} answers ({len(real) - len(ok)} judge replies unusable)")
    ctl_pass = None
    if kinds:
        rep, need, ctl_pass = control_report(done, kinds)
        print("controls (known by construction):")
        for k, (h, n) in rep.items():
            print(f"  {k:<44} {h}/{n}" + (f" = {h / n:.2f}   need >= {need[k]:.2f}" if n else "   (none could be built)"))
        for c in sorted(kinds):
            d = done.get(c)
            if d and d["ok"] and ((kinds[c] == "ref" and d["verdict"] != "good") or (kinds[c] == "swap" and d["verdict"] != "wrong")
                                  or (kinds[c] == "over" and d["verdict"] == "good")):
                it = next(x for x in items if x["id"] == c)
                print(f"  control the judge got wrong: {c} -> {d['verdict']}: {d['reason']}"
                      f"\n        question: {it['question'][:160]}\n        answer shown to the judge: {it['answer'][:300]}")
    if human is not None:
        ag = agreement(human, {i: d["verdict"] for i, d in ok.items()})
        n = ag["n"]
        print(f"calibration on {n} hand-labelled answers:")
        print(f"  exact agreement {ag['agree']}/{n} = {ag['agree'] / n:.2f}  (95% range {ag['ci'][0]:.2f}-{ag['ci'][1]:.2f}), "
              f"kappa {ag['kappa']:.2f}   need agreement >= 0.80")
        print(f"  judge more lenient than you on {ag['lenient']}, more strict on {ag['strict']}   (need lenient minus strict <= 2)")
        print("  rows are your label -> judge label:")
        for (h, j), c in sorted(ag["confusion"].items()):
            print(f"    {h:<14} -> {j:<14} {c}")
        if len(set(human.values())) == 1:
            print("  note: your labels are all one class, so kappa is not informative and a judge that always says that class would "
                  "also agree with you; the controls are the real test. Label some answers that are NOT good (see the README).")
        for i in ag["disagree"]:
            print(f"    {i}: you {human[i]} -> judge {ok[i]['verdict']}\n        {ok[i]['reason']}")
        accepted = passes(ag) and ctl_pass is True
        if not a.controls:
            print("  (not accepted without --controls)")
        print("  VERDICT: " + ("partial judge may be used on all answered partly-answerable questions" if accepted else
              "NOT accepted as is: read the disagreements, change the prompt only as a NEW version (and label fresh answers to re-check)"))
        return
    _, recs = G.load_contexts(a.contexts)
    _, ans_all = G.load_answers(a.answers)
    print_table(table(recs, ans_all, ok), f"{ameta.get('model')} / {ameta.get('context')} context, judged by {model} (prompt {PROMPT_ID})")


if __name__ == "__main__":
    main()