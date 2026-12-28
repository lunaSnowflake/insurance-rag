#!/usr/bin/env python3
"""LLM judge for answer quality, calibrated against your hand labels before it is trusted.

    # 1. calibrate: judge only the answers you labelled, then see how often the judge agrees with you
    python src/rag/judge_answers.py --answers data/eval/answers/dev_v1_retrieved.jsonl --contexts data/eval/contexts/dev_top5.jsonl \
        --golden data/eval/golden_set.jsonl --provider anthropic --model <judge model id> \
        --labels data/eval/labels/dev_v1_to_label.csv --out data/eval/judge/dev_v1_retrieved_calib.jsonl
    # 2. if agreement is good enough (rule below), judge everything
    python src/rag/judge_answers.py ... (same, without --labels) --out data/eval/judge/dev_v1_retrieved_all.jsonl

What is judged: answers to answerable questions that the model answered. Two labels:
  correct   correct | partial | wrong   vs the reference answer (same facts: numbers, durations, conditions, yes/no)
  faithful  true | false                every claim is supported by the CITED excerpts (the judge sees only those)
Not judged (counted by code): abstaining on an answerable question = wrong; abstaining on a trap question = correct;
answering a trap question = wrong.

Rules fixed BEFORE any label or judge result was seen (the negative controls were added after the labels came back almost all
"correct", which makes agreement alone too easy to pass; they were fixed before the judge was run on anything):
  * The judge model must differ from the answering model (a model tends to favour its own wording); refused otherwise.
    A different vendor is better than a different size of the same family.
  * Judge prompt is versioned (PROMPT_ID), temperature 0, no default model id, stored with every run.
  * Calibration rule: the judge is used on the full set only if, on your labels, exact agreement on `correct` is >= 0.80 and on
    `faithful` is >= 0.85, and the judge is not more lenient than you on net by more than 3 of the 30 answers. Whatever the
    outcome, the agreement numbers and the disagreements are reported next to every judged result.
  * Negative controls (--controls, required for acceptance): built from the labelled answers, known bad by construction.
    A swapped answer must not be graded "correct" (>= 0.90 of them); a changed number must not be "correct" and must be
    flagged unfaithful (>= 0.80 each); an appended unsupported sentence must be flagged unfaithful (>= 0.80).
  * With 30 labels the agreement itself has a wide range (Wilson 95% interval is printed); it is evidence, not proof.
"""
from __future__ import annotations

import argparse
import csv
import re
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import generate_answers as G  # noqa: E402
import rewrite_queries as _rq  # noqa: E402
from _env import KeyPool, call_with_pool, load_env  # noqa: E402
from _progress import progress, write  # noqa: E402
from make_label_sheet import cited_text, judgeable  # noqa: E402

PROMPT = """You are grading an answer given by a health-insurance assistant. The question and answer may be in English or in Hindi written in Roman letters (Hinglish); read both naturally.

You are given the customer's question, the REFERENCE answer (checked by a human against the policy), the assistant's ANSWER, and the policy excerpts the answer cites.

Grade two things.

1. correct:
   - "correct": the answer states the same key facts as the reference (numbers, durations, amounts, conditions, yes/no) and does not contradict it. Extra detail is fine if it is supported by the cited excerpts.
   - "partial": it has some of the key facts but misses an important part, or gets one significant detail wrong or unclear.
   - "wrong": it contradicts the reference, misses the key fact, or answers a different question.
2. faithful: true only if EVERY factual claim in the answer is supported by the cited excerpts below. Use no outside knowledge. A claim that is true in real life but not in the excerpts makes it false.

Return exactly one JSON object and nothing else:
{{"correct": "correct" | "partial" | "wrong", "faithful": true | false, "reason": "<one short sentence>"}}

Question: {question}

REFERENCE answer: {reference}

ANSWER: {answer}

Cited policy excerpts:
{excerpts}
JSON:"""
PROMPT_ID = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
LABELS = ("correct", "partial", "wrong")


def build_prompt(item):
    return PROMPT.format(question=item["question"], reference=item["reference"], answer=item["answer"],
                         excerpts=cited_text(item["cited"]) or "(none)")


def parse_judge(text):
    """-> {correct, faithful, reason, ok}. Never raises; a reply that is not the requested JSON has ok=False."""
    bad = {"correct": None, "faithful": None, "reason": (text or "")[:200], "ok": False}
    t = G._FENCE.sub("", (text or "").strip())
    a, b = t.find("{"), t.rfind("}")
    try:
        d = json.loads(t[a:b + 1]) if 0 <= a < b else None
    except ValueError:
        d = None
    if not isinstance(d, dict) or d.get("correct") not in LABELS or not isinstance(d.get("faithful"), bool):
        return bad
    return {"correct": d["correct"], "faithful": d["faithful"], "reason": str(d.get("reason", ""))[:300], "ok": True}


# ---------------------------------------------------------------- agreement
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kappa(a, b):
    """Cohen's kappa: agreement beyond what chance would give. 1 = perfect, 0 = no better than chance."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(human, judge):
    """human/judge: {id: (correct, faithful)}. Returns a dict of the calibration numbers."""
    ids = sorted(set(human) & set(judge))
    hc, jc = [human[i][0] for i in ids], [judge[i][0] for i in ids]
    hf, jf = [human[i][1] for i in ids], [judge[i][1] for i in ids]
    rank = {"wrong": 0, "partial": 1, "correct": 2}
    lenient = sum(rank[j] > rank[h] for h, j in zip(hc, jc))
    strict = sum(rank[j] < rank[h] for h, j in zip(hc, jc))
    ac, af = sum(x == y for x, y in zip(hc, jc)), sum(x == y for x, y in zip(hf, jf))
    return {"n": len(ids), "correct_agree": ac, "correct_ci": wilson(ac, len(ids)), "correct_kappa": kappa(hc, jc),
            "faithful_agree": af, "faithful_ci": wilson(af, len(ids)), "faithful_kappa": kappa(hf, jf),
            "judge_more_lenient": lenient, "judge_more_strict": strict,
            "confusion": Counter(zip(hc, jc)), "disagree": [i for i, x, y in zip(ids, hc, jc) if x != y],
            "disagree_faithful": [i for i, x, y in zip(ids, hf, jf) if x != y]}


def passes(ag):
    n = ag["n"]
    return bool(n and ag["correct_agree"] / n >= 0.80 and ag["faithful_agree"] / n >= 0.85
                and ag["judge_more_lenient"] - ag["judge_more_strict"] <= 3)


# ---------------------------------------------------------------- negative controls
# Why: if nearly all hand labels are "correct", a judge that rubber-stamps everything "correct" would still agree with them.
# So we also test the judge on answers that are known to be bad BY CONSTRUCTION (no human label needed):
#   swap    the answer to a different question                -> must NOT be graded "correct"
#   number  a number in the answer changed (e.g. 15 -> 22)    -> must NOT be "correct" and must be faithful=false
#   claim   an unsupported sentence appended to the answer    -> must be faithful=false
UNSUPPORTED = ["This benefit is also available from the first day with no waiting period.",
               "Any claim under this cover is settled within 24 hours."]
NUM = re.compile(r"\b\d+\b")


def _fact_number(answer, reference, cited):
    """First number in the answer that is a stated FACT: not a citation marker like [2], not part of a decimal or version
    like 3.0, and present in both the reference answer and the cited excerpts. Changing it contradicts the policy by
    construction. (v1 of this builder also changed citation markers and plan version numbers, which are not facts;
    that was a bug in the control, found after the first run, and is reported in the README.)"""
    ref = set(NUM.findall(reference))
    src = set(NUM.findall(cited_text(cited)))
    for m in NUM.finditer(answer):
        pre, post = answer[:m.start()], answer[m.end():]
        if pre.rfind("[") > pre.rfind("]"):
            continue                                              # inside [..]: a citation marker
        if (m.start() >= 2 and answer[m.start() - 1] == "." and answer[m.start() - 2].isdigit()) or \
                (post[:1] == "." and post[1:2].isdigit()):
            continue                                              # part of a decimal or version number
        if m.group() in ref and m.group() in src:
            return m
    return None


def make_controls(items, seed=7):
    """items: judgeable dicts. Returns [(control_item, kind)]; ids are 'ctl-<kind>-<id>' so they resume like real items.
    The number control's id also carries a hash of the changed answer, so an older, differently built control is never reused."""
    items = sorted(items, key=lambda x: x["id"])
    out = []
    for k, it in enumerate(items):
        # shift is in 1..len-1, so a question is never swapped with itself
        other = items[(k + 1 + seed % (len(items) - 1)) % len(items)] if len(items) > 1 else None
        if other:
            out.append(({**it, "id": f"ctl-swap-{it['id']}", "answer": other["answer"], "cited": other["cited"]}, "swap"))
        hit = _fact_number(it["answer"], it["reference"], it["cited"])
        if hit:
            changed = it["answer"][:hit.start()] + str(int(hit.group()) + 7) + it["answer"][hit.end():]
            tag = hashlib.sha256(changed.encode()).hexdigest()[:6]
            out.append(({**it, "id": f"ctl-number-{it['id']}-{tag}", "answer": changed}, "number"))
        out.append(({**it, "id": f"ctl-claim-{it['id']}", "answer": it["answer"] + " " + UNSUPPORTED[k % 2]}, "claim"))
    return out


def control_report(judged, kinds):
    """judged: {id: judge dict}; kinds: {control id: kind}. Returns {metric: (hits, n)} and whether the rule is met."""
    by = {"swap": [], "number": [], "claim": []}
    for cid, kind in kinds.items():
        if cid in judged and judged[cid]["ok"]:
            by[kind].append(judged[cid])
    r = {"swap not graded correct": (sum(d["correct"] != "correct" for d in by["swap"]), len(by["swap"])),
         "number-change not graded correct": (sum(d["correct"] != "correct" for d in by["number"]), len(by["number"])),
         "number-change flagged unfaithful": (sum(not d["faithful"] for d in by["number"]), len(by["number"])),
         "unsupported claim flagged unfaithful": (sum(not d["faithful"] for d in by["claim"]), len(by["claim"]))}
    need = {"swap not graded correct": 0.90, "number-change not graded correct": 0.80,
            "number-change flagged unfaithful": 0.80, "unsupported claim flagged unfaithful": 0.80}
    ok = all(n > 0 and h / n >= need[k] for k, (h, n) in r.items())
    return r, need, ok


def quality_table(recs, answers, judged):
    """One outcome per question. Judge-graded: answered answerable questions. By rule (no judge): a false abstain, an
    unparseable reply, or an answer to a trap question is 'wrong'; abstaining on a trap question is 'correct'.
    Returns (rows, n_unjudged); a question whose judge reply is missing is left out of rows and counted in n_unjudged."""
    rows, unjudged = [], 0
    for r in recs:
        d = answers.get(r["id"])
        if d is None:
            continue
        part = r["type"] == "partial"      # partly answerable: reported on its own, not in the headline "answerable" numbers
        p, base = d["parsed"], {"id": r["id"], "type": r["type"], "language": r["language"], "partial": part,
                                "answerable": bool(r["gold_chunks"]) and not part}
        if not r["gold_chunks"] and not part:
            rows.append({**base, "outcome": "correct" if p["abstain"] else "wrong", "faithful": None, "how": "rule"})
        elif not p["parse_ok"] or p["abstain"]:
            rows.append({**base, "outcome": "wrong", "faithful": None, "how": "rule (abstained)" if p["abstain"] else "rule (unparseable)"})
        elif r["id"] in judged and judged[r["id"]]["ok"]:
            rows.append({**base, "outcome": judged[r["id"]]["correct"], "faithful": judged[r["id"]]["faithful"], "how": "judge"})
        else:
            unjudged += 1
    return rows, unjudged


def print_quality(rows, unjudged, label):
    def share(rs, f):
        n = len(rs)
        k = sum(f(r) for r in rs)
        lo, hi = wilson(k, n)
        return f"{k}/{n} = {k / n:.2f}  (95% range {lo:.2f}-{hi:.2f})" if n else "n/a"
    print(f"\nanswer quality, {label}: {len(rows)} questions" + (f"  ({unjudged} left out: judge reply unusable)" if unjudged else ""))
    ans = [r for r in rows if r["answerable"]]
    part = [r for r in rows if r.get("partial")]
    trap = [r for r in rows if not r["answerable"] and not r.get("partial")]
    given = [r for r in ans if r["how"] == "judge"]
    print(f"  answerable questions, graded correct         {share(ans, lambda r: r['outcome'] == 'correct')}")
    print(f"  answerable questions, correct or partial     {share(ans, lambda r: r['outcome'] != 'wrong')}")
    print(f"  ...of the answers actually given, correct    {share(given, lambda r: r['outcome'] == 'correct')}")
    print(f"  ...of the answers actually given, faithful   {share(given, lambda r: r['faithful'])}")
    print(f"  trap questions answered correctly (abstained) {share(trap, lambda r: r['outcome'] == 'correct')}")
    if part:
        print(f"  partly answerable, graded correct            {share(part, lambda r: r['outcome'] == 'correct')}")
        print(f"  partly answerable, flat abstain (a miss)     {share(part, lambda r: r['how'].startswith('rule (abstained)'))}")
    for key in ("language", "type"):
        print(f"  by {key}  (answerable, graded correct):")
        for v in sorted({r[key] for r in ans}):
            sub = [r for r in ans if r[key] == v]
            print(f"    {v:<14} {share(sub, lambda r: r['outcome'] == 'correct')}")
    for key in ("language", "type"):
        print(f"  by {key}  (of the answers actually given, graded correct; abstentions left out):")
        for v in sorted({r[key] for r in given}):
            sub = [r for r in given if r[key] == v]
            print(f"    {v:<14} {share(sub, lambda r: r['outcome'] == 'correct')}")


def load_labels(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        c, f = (r.get("human_correct") or "").strip().lower(), (r.get("human_faithful") or "").strip().lower()
        if c in LABELS and f in ("yes", "no"):
            out[r["id"]] = (c, f == "yes")
    return out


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


def main(argv=None, sleep=time.sleep):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--provider", required=True, choices=list(G.PROVIDERS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--labels", type=Path, help="your filled label sheet: judge only these answers and print agreement")
    ap.add_argument("--ids", type=Path, help="text file, one question id per line: judge only these (see make_flip_sample.py)")
    ap.add_argument("--key-env", default=None, help="name of the environment variable that holds the API key for this run "
                    "(default: the provider's usual one). One key per run; the code never switches keys on a rate limit")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=G.MAX_TOKENS)
    ap.add_argument("--allow-same-model", action="store_true")
    ap.add_argument("--quality-out", type=Path, help="with no --labels: also write the per-question outcome here (JSON lines)")
    ap.add_argument("--controls", action="store_true",
                    help="also judge known-bad answers (swapped, number changed, unsupported claim) built from the judged items")
    a = ap.parse_args(argv)
    load_env()

    ameta, _ = G.load_answers(a.answers)
    if a.provider != "echo" and not a.model:
        raise SystemExit("--model is required: the result is only meaningful with the exact judge model named")
    model = a.model or "echo"
    if model == ameta.get("model") and not a.allow_same_model:
        raise SystemExit(f"the judge ({model}) is the same model that wrote the answers; use a different one "
                         "(or --allow-same-model, which must then be stated next to the results)")
    fn, env = G.PROVIDERS[a.provider]
    # env = a.key_env or env       # which variable holds the key for this run (one key per run; no automatic switching)
    pool = KeyPool(env) if env else KeyPool("_NO_KEY_", {"_NO_KEY_": "x"})
    # if (a.key_env or env) and not len(pool):
    if env and not len(pool):
        raise SystemExit(f"set {env}")
    print(f"{a.provider}: {pool.describe()}" if env else f"{a.provider}: no key needed")

    items = judgeable(a.contexts, a.answers, a.golden)
    if a.ids:
        want = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip() and not l.startswith("#")}
        items = [it for it in items if it["id"] in want]
        print(f"--ids: {len(items)} of {len(want)} listed questions have a judgeable answer in {a.answers.name}")
    human = load_labels(a.labels) if a.labels else None
    if human is not None:
        if not human:
            raise SystemExit(f"{a.labels} has no complete labels yet (need human_correct and human_faithful on each row)")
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
    print(f"judge {model}  prompt {PROMPT_ID}  answers by {ameta.get('model')}: {len(done)} done, {len(todo)} to do")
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
    real_ids = {it["id"] for it in items if it["id"] not in kinds}
    ok = {i: d for i, d in done.items() if d["ok"] and i in real_ids}
    print(f"\njudged {len(ok)} of {len(real_ids)} answers ({len(real_ids) - len(ok)} judge replies unusable)")
    ctl_pass = None
    if kinds:
        rep_, need, ctl_pass = control_report(done, kinds)
        print("negative controls (answers known to be bad by construction):")
        for k, (h, n) in rep_.items():
            print(f"  {k:<40} {h}/{n}" + (f" = {h / n:.2f}   need >= {need[k]:.2f}" if n else "   (none could be built)"))
        missed = [(c, kinds[c]) for c in sorted(kinds) if c in done and done[c]["ok"] and (
            (kinds[c] != "claim" and done[c]["correct"] == "correct") or (kinds[c] != "swap" and done[c]["faithful"]))]
        if missed:
            print("  controls the judge let through (bad answer graded fine):")
            for c, kd in missed:
                it = next(x for x in items if x["id"] == c)
                print(f"    {c}: graded {done[c]['correct']}/{'faithful' if done[c]['faithful'] else 'unfaithful'}"
                      f"\n        answer: {it['answer'][:200]}\n        judge: {done[c]['reason']}")
    if human is not None:
        ag = agreement(human, {i: (d["correct"], d["faithful"]) for i, d in ok.items()})
        n = ag["n"]
        print(f"calibration on {n} hand-labelled answers:")
        print(f"  correct   exact agreement {ag['correct_agree']}/{n} = {ag['correct_agree'] / n:.2f}  "
              f"(95% range {ag['correct_ci'][0]:.2f}-{ag['correct_ci'][1]:.2f}), kappa {ag['correct_kappa']:.2f}   need >= 0.80")
        print(f"  faithful  exact agreement {ag['faithful_agree']}/{n} = {ag['faithful_agree'] / n:.2f}  "
              f"(95% range {ag['faithful_ci'][0]:.2f}-{ag['faithful_ci'][1]:.2f}), kappa {ag['faithful_kappa']:.2f}   need >= 0.85")
        print(f"  judge more lenient than you on {ag['judge_more_lenient']}, more strict on {ag['judge_more_strict']}   "
              "(need lenient minus strict <= 3)")
        print("  rows are your label -> judge label:")
        for (h, j), c in sorted(ag["confusion"].items()):
            print(f"    {h:<8} -> {j:<8} {c}")
        print(f"  disagree on correctness: {ag['disagree']}\n  disagree on faithfulness: {ag['disagree_faithful']}")
        print("  the judge's reason for each disagreement (you said -> judge said):")
        for i in sorted(set(ag["disagree"]) | set(ag["disagree_faithful"])):
            h, j = human[i], ok[i]
            print(f"    {i}: correct {h[0]} -> {j['correct']}, faithful {'yes' if h[1] else 'no'} -> {'yes' if j['faithful'] else 'no'}"
                  f"\n        {j['reason']}")
        if len(set(h[0] for h in human.values())) == 1:
            print("  note: your labels are all one class, so kappa is not informative and a judge that always says "
                  "'correct' would also agree with you; the negative controls above are the real test.")
        accepted = passes(ag) and ctl_pass is True
        if not a.controls:
            print("  (not accepted without --controls: they test that the judge notices bad answers)")
        print("  VERDICT: " + ("judge may be used on the full set" if accepted else
              "judge NOT accepted as is (agreement rule or negative controls failed); read the disagreements, then change the judge prompt as a NEW version "
              "(and label fresh answers to re-check, since these labels then were used to tune it)"))
    else:
        c = Counter(d["correct"] for d in ok.values())
        print(f"  correct {c['correct']}  partial {c['partial']}  wrong {c['wrong']}   faithful {sum(d['faithful'] for d in ok.values())}/{len(ok)}")
        if a.ids:
            print("  (a sample was judged, so the whole-set quality table is not printed: its rates would count every unjudged "
                  "question as left out. Split this sample with summarise_flip_judge.py.)")
            return
        _, recs = G.load_contexts(a.contexts)
        _, ans_all = G.load_answers(a.answers)
        rows, unj = quality_table(recs, ans_all, ok)
        print_quality(rows, unj, f"{ameta.get('model')} / {ameta.get('context')} context, judged by {model} (prompt {PROMPT_ID})")
        if a.quality_out:
            a.quality_out.parent.mkdir(parents=True, exist_ok=True)
            a.quality_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()