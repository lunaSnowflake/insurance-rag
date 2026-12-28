import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import generate_answers as G
import judge_partial as P


def chunk(i):
    return dict(chunk_id=f"d:{i}", doc_id="d", insurer="X", plan="P", clause_number=str(i), clause_title="t", page_start=1,
                page_end=1, text=f"clause text {i}")


def setup(tmp_path, n=6):
    """n partly answerable questions: q00..q(n-1) answered, 'flat' abstained; plus one ordinary lookup that must be ignored."""
    recs, ans, gold = [], [], []
    for k in range(n):
        qid = f"q{k:02d}"
        recs.append(dict(id=qid, question=f"question {k}?", type="partial", language="en" if k % 2 else "hinglish", insurer="x",
                         gold_chunks=[f"d:{k}"], retrieved=[chunk(k)], gold_context=[chunk(k)]))
        ans.append({"id": qid, "raw": "", "shown": [f"d:{k}"], "ms": 1,
                    "parsed": dict(abstain=False, answer=f"supported {k}; the rest is not stated [1]", citations=[1], bad_citations=[], parse_ok=True)})
        gold.append(dict(id=qid, reference_answer=f"ref {k}: supported part; the rest is not stated"))
    for qid, typ, ab in (("flat", "partial", True), ("look", "lookup", False)):
        recs.append(dict(id=qid, question="x?", type=typ, language="en", insurer="x", gold_chunks=["d:1"], retrieved=[chunk(1)], gold_context=[chunk(1)]))
        ans.append({"id": qid, "raw": "", "shown": ["d:1"], "ms": 1,
                    "parsed": dict(abstain=ab, answer="not in policy" if ab else "a [1]", citations=[] if ab else [1], bad_citations=[], parse_ok=True)})
        gold.append(dict(id=qid, reference_answer="r"))
    c, a, g = tmp_path / "c.jsonl", tmp_path / "a.jsonl", tmp_path / "g.jsonl"
    c.write_text(json.dumps({"_meta": {"split": "dev"}}) + "\n" + "\n".join(json.dumps(r) for r in recs))
    a.write_text(json.dumps({"_meta": {"model": "answerer", "prompt_id": "p1", "context": "gold"}}) + "\n" + "\n".join(json.dumps(r) for r in ans))
    g.write_text("\n".join(json.dumps(r) for r in gold))
    return c, a, g


def test_only_answered_partial_questions_are_items(tmp_path):
    c, a, g = setup(tmp_path)
    ids = [it["id"] for it in P.partial_items(c, a, g)]
    assert ids == [f"q{k:02d}" for k in range(6)]          # not 'flat' (abstained) and not 'look' (a lookup)


def test_parse_accepts_only_the_three_verdicts():
    assert P.parse_judge('{"verdict": "good", "faithful": true, "reason": "r"}')["ok"]
    assert P.parse_judge('```json\n{"verdict": "gap_not_named", "faithful": false, "reason": "r"}\n```')["verdict"] == "gap_not_named"
    for bad in ('{"verdict": "correct", "faithful": true}', '{"verdict": "good", "faithful": "yes"}', "nope", ""):
        assert not P.parse_judge(bad)["ok"]


def test_prompt_id_is_stable_and_prompt_has_all_fields(tmp_path):
    c, a, g = setup(tmp_path)
    it = P.partial_items(c, a, g)[0]
    text = P.build_prompt(it)
    assert "question 0?" in text and "ref 0" in text and "clause text 0" in text and len(P.PROMPT_ID) == 8


def test_agreement_and_acceptance_rule():
    h = {f"q{k}": "good" for k in range(10)}
    assert P.passes(P.agreement(h, dict(h)))
    lenient = {**{f"q{k}": "wrong" for k in range(10)}}
    ag = P.agreement(lenient, {f"q{k}": "good" for k in range(10)})
    assert ag["lenient"] == 10 and not P.passes(ag)
    mixed = P.agreement({"a": "wrong", "b": "good"}, {"a": "gap_not_named", "b": "good"})
    assert mixed["agree"] == 1 and mixed["lenient"] == 1 and mixed["strict"] == 0


def test_labels_loader_ignores_unfilled_and_unknown(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("id,human_verdict\nq1,Good\nq2,\nq3,maybe\nq4,gap_not_named\n")
    assert P.load_labels(p) == {"q1": "good", "q4": "gap_not_named"}


def test_controls_are_built_per_question_and_never_swap_with_self(tmp_path):
    c, a, g = setup(tmp_path)
    items = P.partial_items(c, a, g)
    ctl = P.make_controls(items)
    kinds = {x["id"]: k for x, k in ctl}
    assert sum(k == "ref" for k in kinds.values()) == 6 and sum(k == "swap" for k in kinds.values()) == 6
    by = {x["id"]: x for x in items}
    for x, k in ctl:
        base = by[x["id"].split("-")[2]]
        if k == "ref":
            assert x["answer"] == base["reference"]
        if k == "swap":
            assert x["answer"] != base["answer"]
        if k == "over":
            assert x["answer"].startswith(base["answer"]) and P.OVERCLAIM in x["answer"]


def test_table_counts_flat_abstain_and_ignores_other_types(tmp_path):
    c, a, g = setup(tmp_path)
    _, recs = G.load_contexts(c)
    _, ans = G.load_answers(a)
    judged = {"q00": {"ok": True, "verdict": "good", "faithful": True}, "q01": {"ok": True, "verdict": "gap_not_named", "faithful": True},
              "q02": {"ok": True, "verdict": "wrong", "faithful": False}}
    rows = P.table(recs, ans, judged)
    c_ = {r["outcome"] for r in rows}
    assert len(rows) == 7 and "flat abstain" in c_ and "unjudged" in c_ and "look" not in {r["id"] for r in rows}


def run(tmp_path, monkeypatch, reply, extra=()):
    c, a, g = setup(tmp_path)
    calls = []

    def fake(model, key, prompt, **kw):
        calls.append(prompt)
        return reply(prompt)
    monkeypatch.setitem(G.PROVIDERS, "echo", (fake, None))
    out = tmp_path / "j.jsonl"
    return ["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--provider", "echo", "--out", str(out), "--pause", "0", *extra], out, calls


GOOD = '{"verdict": "good", "faithful": true, "reason": "ok"}'


def test_full_run_prints_table_and_resumes(tmp_path, monkeypatch, capsys):
    args, out, calls = run(tmp_path, monkeypatch, lambda p: GOOD)
    with pytest.raises(SystemExit, match="same model that wrote the answers"):
        P.main(args + ["--model", "answerer"], sleep=lambda s: None)
    P.main(args + ["--model", "judge-x"], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert len(calls) == 6 and "good 6" in text and "flat abstain" in text and "6/7" in text
    P.main(args + ["--model", "judge-x"], sleep=lambda s: None)
    assert len(calls) == 6                                             # resumed, nothing to call
    with pytest.raises(SystemExit, match="use a new --out"):
        P.main(args + ["--model", "judge-y"], sleep=lambda s: None)


def test_calibration_with_controls_accepts_a_sensible_judge_and_rejects_a_rubber_stamp(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "l.csv"
    labels.write_text("id,human_verdict\n" + "\n".join(f"q{k:02d},good" for k in range(6)))

    def sensible(prompt):                                              # grades by what the prompt contains
        ans = prompt.split("ANSWER:")[1].split("Cited policy")[0]
        qn = prompt.split("Question: question ")[1].split("?")[0]
        if "supported" in ans and f"supported {qn};" not in ans and f"ref {qn}:" not in ans:
            return '{"verdict": "wrong", "faithful": true, "reason": "other question"}'
        if "fully covered" in ans:
            return '{"verdict": "gap_not_named", "faithful": false, "reason": "invented"}'
        if "supported" in ans or "ref " in ans:
            return GOOD
        return '{"verdict": "wrong", "faithful": true, "reason": "other"}'
    args, out, calls = run(tmp_path, monkeypatch, sensible, ["--labels", str(labels), "--controls"])
    P.main(args + ["--model", "judge-x"], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert "6/6 = 1.00" in text and "partial judge may be used" in text and "all one class" in text
    # a judge that says "good" to everything agrees with all-good labels but fails the controls
    args2, out2, _ = run(tmp_path, monkeypatch, lambda p: GOOD, ["--labels", str(labels), "--controls"])
    args2[args2.index("--out") + 1] = str(tmp_path / "j2.jsonl")
    P.main(args2 + ["--model", "judge-x"], sleep=lambda s: None)
    text2 = capsys.readouterr().out
    assert "NOT accepted" in text2 and "answer shown to the judge:" in text2 and "question: question" in text2


def test_make_sheet_writes_only_answered_partials_and_never_overwrites(tmp_path):
    c, a, g = setup(tmp_path)
    sheet = tmp_path / "s.csv"
    base = ["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--make-sheet", str(sheet), "--n", "4"]
    P.main(base)
    rows = list(csv.DictReader(open(sheet, encoding="utf-8")))
    assert len(rows) == 4 and all(r["human_verdict"] == "" and r["id"].startswith("q") for r in rows)
    with pytest.raises(SystemExit, match="not overwriting"):
        P.main(base)


def test_swap_partner_is_the_least_related_answer_with_no_shared_excerpt():
    def it(i, q, ref, ans, chunk):
        return {"id": i, "question": q, "reference": ref, "answer": ans, "cited": [{"chunk_id": chunk, "text": "t"}]}
    a = it("a", "moratorium period portability migration sixty months", "moratorium applies after portability", "x", "c1")
    near = it("b", "other", "other", "moratorium sixty months portability migration credits counted", "c2")     # same topic
    far = it("c", "other", "other", "grievance ombudsman address helpline telephone", "c3")                      # different topic
    same_chunk = it("d", "other", "other", "zzzz unrelated words only", "c1")                                  # shares an excerpt
    assert P.pick_swap_partner(a, [a, near, far, same_chunk])["id"] == "c"
    ctl = dict((k, x) for x, k in P.make_controls([a, near, far, same_chunk]) if x["id"].startswith("ctl-swap-a-"))
    assert ctl["swap"]["answer"] == far["answer"] and ctl["swap"]["id"] == "ctl-swap-a-c"