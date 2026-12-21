import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import generate_answers as G
import judge_answers as J
import make_label_sheet as M


def chunk(i, text="15 days grace"):
    return dict(chunk_id=f"d:{i}", doc_id="d", insurer="X", plan="P", clause_number=str(i), clause_title="t",
                page_start=1, page_end=1, text=text)


def setup(tmp_path, n=8):
    """n answerable questions (alternating en/hinglish, two types), q_trap answered wrongly, q_abs abstained."""
    recs, ans, gold = [], [], []
    for k in range(n):
        qid = f"q{k:02d}"
        recs.append(dict(id=qid, question=f"question {k}?", type="lookup" if k % 2 else "table",
                         language="en" if k < n // 2 else "hinglish", insurer="x", gold_chunks=[f"d:{k}"],
                         retrieved=[chunk(k), chunk(99)], gold_context=[chunk(k)]))
        ans.append({"id": qid, "raw": "", "shown": [f"d:{k}", "d:99"], "ms": 1,
                    "parsed": dict(abstain=False, answer=f"answer {k} [1]", citations=[1], bad_citations=[], parse_ok=True)})
        gold.append(dict(id=qid, reference_answer=f"ref {k}"))
    recs.append(dict(id="trap", question="t?", type="no_answer", language="en", insurer="x", gold_chunks=[],
                     retrieved=[chunk(1)], gold_context=[]))
    ans.append({"id": "trap", "raw": "", "shown": ["d:1"], "ms": 1,
                "parsed": dict(abstain=False, answer="made up [1]", citations=[1], bad_citations=[], parse_ok=True)})
    recs.append(dict(id="abs", question="a?", type="lookup", language="en", insurer="x", gold_chunks=["d:1"],
                     retrieved=[chunk(2)], gold_context=[chunk(1)]))
    ans.append({"id": "abs", "raw": "", "shown": ["d:2"], "ms": 1,
                "parsed": dict(abstain=True, answer="not in policy", citations=[], bad_citations=[], parse_ok=True)})
    c, a, g = tmp_path / "c.jsonl", tmp_path / "a.jsonl", tmp_path / "g.jsonl"
    c.write_text(json.dumps({"_meta": {"split": "dev"}}) + "\n" + "\n".join(json.dumps(r) for r in recs))
    a.write_text(json.dumps({"_meta": {"model": "answerer", "prompt_id": "p1"}}) + "\n" + "\n".join(json.dumps(r) for r in ans))
    g.write_text("\n".join(json.dumps(r) for r in gold))
    return c, a, g


def test_only_answered_answerable_questions_are_judgeable(tmp_path):
    c, a, g = setup(tmp_path)
    ids = [it["id"] for it in M.judgeable(c, a, g)]
    assert "trap" not in ids and "abs" not in ids and len(ids) == 8
    it = M.judgeable(c, a, g)[0]
    assert it["reference"] == "ref 0" and it["cited"][0]["chunk_id"] == "d:0"


def test_pick_is_deterministic_stratified_and_never_overwrites(tmp_path):
    c, a, g = setup(tmp_path)
    items = M.judgeable(c, a, g)
    p1, p2 = M.pick(items, 4, seed=7), M.pick(items, 4, seed=7)
    assert [x["id"] for x in p1] == [x["id"] for x in p2]
    assert {x["language"] for x in p1} == {"en", "hinglish"} and {x["type"] for x in p1} == {"lookup", "table"}
    assert len(M.pick(items, 100)) == 8
    out = tmp_path / "l" / "sheet.csv"
    M.main(["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--n", "4", "--out", str(out)])
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 4 and rows[0]["human_correct"] == "" and "15 days grace" in rows[0]["cited_excerpts"]
    assert "reference_answer" in rows[0] and "judge" not in " ".join(rows[0]).lower()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        M.main(["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--out", str(out)])


def test_judge_prompt_and_parser():
    it = dict(question="q?", reference="ref", answer="ans [1]", cited=[chunk(1)])
    p = J.build_prompt(it)
    assert "REFERENCE answer: ref" in p and "ANSWER: ans [1]" in p and "15 days grace" in p and len(J.PROMPT_ID) == 8
    ok = J.parse_judge('```json\n{"correct": "partial", "faithful": false, "reason": "missing 30 days"}\n```')
    assert ok == {"correct": "partial", "faithful": False, "reason": "missing 30 days", "ok": True}
    for bad in ["", "nope", '{"correct": "great", "faithful": true}', '{"correct": "correct", "faithful": "yes"}']:
        assert J.parse_judge(bad)["ok"] is False


def test_agreement_kappa_and_rule():
    assert J.kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(J.kappa(list("aabb"), list("abab"))) < 1e-9          # agreement no better than chance
    lo, hi = J.wilson(24, 30)
    assert 0.6 < lo < 0.8 < hi < 0.95
    h = {f"q{i}": ("correct", True) for i in range(10)}
    j = dict(h)
    assert J.passes(J.agreement(h, j))
    j["q0"] = ("wrong", True)
    ag = J.agreement(h, j)
    assert ag["correct_agree"] == 9 and ag["judge_more_strict"] == 1 and ag["disagree"] == ["q0"]
    for i in range(1, 5):
        j[f"q{i}"] = ("wrong", True)
    assert not J.passes(J.agreement(h, j))                           # 5 of 10 disagree
    lenient = {f"q{i}": ("wrong", True) for i in range(10)}
    assert J.agreement(lenient, h)["judge_more_lenient"] == 10 and not J.passes(J.agreement(lenient, h))


def test_labels_loader_ignores_incomplete_rows(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("id,human_correct,human_faithful\nq1,Correct,YES\nq2,,yes\nq3,wrong,maybe\nq4,partial,no\n")
    assert J.load_labels(p) == {"q1": ("correct", True), "q4": ("partial", False)}


def _run(tmp_path, monkeypatch, replies, extra=()):
    c, a, g = setup(tmp_path)
    labels = tmp_path / "labels.csv"
    labels.write_text("id,human_correct,human_faithful\n" + "\n".join(f"q{k:02d},correct,yes" for k in range(8)))
    calls = []

    def fake(model, key, prompt, **kw):
        calls.append(prompt)
        return replies(len(calls))
    monkeypatch.setitem(G.PROVIDERS, "echo", (fake, None))
    out = tmp_path / "j.jsonl"
    args = ["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--provider", "echo", "--out", str(out),
            "--pause", "0", "--labels", str(labels), *extra]
    return args, out, calls


def test_judge_refuses_same_model_then_calibrates_and_resumes(tmp_path, monkeypatch, capsys):
    good = '{"correct": "correct", "faithful": true, "reason": "ok"}'
    args, out, calls = _run(tmp_path, monkeypatch, lambda n: good)
    with pytest.raises(SystemExit, match="same model that wrote the answers"):
        J.main(args + ["--model", "answerer"], sleep=lambda s: None)
    J.main(args + ["--model", "judge-x"], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert "8/8 = 1.00" in text and len(calls) == 8
    assert "VERDICT: judge NOT accepted" in text and "not accepted without --controls" in text
    J.main(args + ["--model", "judge-x"], sleep=lambda s: None)       # resumes: nothing left to call
    assert len(calls) == 8
    with pytest.raises(SystemExit, match="use a new --out"):
        J.main(args + ["--model", "judge-y"], sleep=lambda s: None)


def test_judge_retries_bad_json_and_reports_failed_calibration(tmp_path, monkeypatch, capsys):
    bad = '{"correct": "wrong", "faithful": false, "reason": "x"}'
    args, out, calls = _run(tmp_path, monkeypatch, lambda n: "garbage" if n == 1 else bad)
    J.main(args + ["--model", "judge-x"], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert len(calls) == 9 and "VERDICT: judge NOT accepted" in text and "correct  -> wrong" in text
    d = J.load_judged(out)[1]
    assert d["q00"]["attempts"] == 2 and d["q00"]["ok"]


def test_controls_are_built_from_real_items_and_are_bad_by_construction(tmp_path):
    c, a, g = setup(tmp_path)
    items = M.judgeable(c, a, g)
    for it in items:
        it["answer"] = f"The grace period is 15 days [{it['id']}]"
        it["reference"] = "15 days"
    ctl = J.make_controls(items)
    kinds = {x["id"]: k for x, k in ctl}
    assert sum(k == "swap" for k in kinds.values()) == 8 and sum(k == "number" for k in kinds.values()) == 8
    sw = next(x for x, k in ctl if k == "swap")
    orig = next(i for i in items if i["id"] == sw["id"].replace("ctl-swap-", ""))
    assert sw["answer"] != orig["answer"] and sw["reference"] == orig["reference"] and sw["question"] == orig["question"]
    nb = next(x for x, k in ctl if k == "number")
    assert "22 days" in nb["answer"] and "15" not in nb["answer"].split("[")[0]
    cl = next(x for x, k in ctl if k == "claim")
    assert cl["answer"].startswith("The grace period is 15 days") and cl["answer"].split("] ", 1)[1] in J.UNSUPPORTED
    assert not any(x["id"] in {i["id"] for i in items} for x, _ in ctl)
    no_num = J.make_controls([{**items[0], "answer": "see policy", "reference": "ref"}])
    assert [k for _, k in no_num] == ["claim"]


def test_control_report_thresholds():
    kinds = {"s1": "swap", "n1": "number", "c1": "claim"}
    good = {"s1": dict(ok=True, correct="wrong", faithful=True), "n1": dict(ok=True, correct="wrong", faithful=False),
            "c1": dict(ok=True, correct="correct", faithful=False)}
    rep, need, ok = J.control_report(good, kinds)
    assert ok and rep["swap not graded correct"] == (1, 1)
    rubber = {k: dict(ok=True, correct="correct", faithful=True) for k in kinds}
    assert not J.control_report(rubber, kinds)[2]                    # a rubber-stamp judge fails the controls


def test_judge_with_controls_rejects_rubber_stamp_even_if_labels_agree(tmp_path, monkeypatch, capsys):
    good = '{"correct": "correct", "faithful": true, "reason": "ok"}'
    args, out, calls = _run(tmp_path, monkeypatch, lambda n: good)
    J.main(args + ["--model", "judge-x", "--controls"], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert "8/8 = 1.00" in text and "negative controls" in text and "VERDICT: judge NOT accepted" in text
    assert "kappa is not informative" in text and len(calls) > 8
    assert len(J.load_judged(out)[1]) > 8


def test_openrouter_provider_parses_and_flags_truncation(monkeypatch):
    seen = {}

    def fake(url, headers, body, **kw):
        seen.update(url=url, headers=headers, body=body)
        return seen["resp"]
    monkeypatch.setattr(G, "post_json", fake)
    seen["resp"] = {"choices": [{"finish_reason": "stop", "message": {"content": '{"a": 1}'}}]}
    assert G.call_openrouter("nvidia/x:free", "K", "p", max_tokens=99) == '{"a": 1}'
    assert seen["headers"]["Authorization"] == "Bearer K" and seen["body"]["max_tokens"] == 99 and seen["body"]["temperature"] == 0.0
    seen["resp"] = {"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}
    with pytest.raises(G.Truncated):
        G.call_openrouter("m", "K", "p")
    seen["resp"] = {"choices": [{"finish_reason": "stop", "message": {"content": None}}]}
    with pytest.raises(ValueError, match="empty reply"):
        G.call_openrouter("m", "K", "p")
    seen["resp"] = {"error": {"code": 502, "message": "upstream"}}
    with pytest.raises(RuntimeError, match="provider error"):
        G.call_openrouter("m", "K", "p")
    assert G.PROVIDERS["openrouter"][1] == "OPENROUTER_API_KEY"


def test_retry_after_falls_back_to_openrouter_reset_header():
    import rewrite_queries as W
    class E:                                   # minimal stand-in for urllib's HTTPError
        def __init__(self, h): self.headers = h
    assert W._retry_after(E({"X-RateLimit-Reset": str(int((1000 + 30) * 1000))}), now=lambda: 1000) == 31.0
    assert W._retry_after(E({"X-RateLimit-Reset": str(int((1000 + 36000) * 1000))}), now=lambda: 1000) is None   # daily quota
    assert W._retry_after(E({"Retry-After": "5", "X-RateLimit-Reset": "1"})) == 5.0
    assert W._retry_after(E({})) is None


def test_groq_provider_uses_its_url_and_a_user_agent(monkeypatch):
    seen = {}

    def fake(url, headers, body, **kw):
        seen.update(url=url, headers=headers)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
    monkeypatch.setattr(G, "post_json", fake)
    G.call_groq("openai/gpt-oss-120b", "K", "p")
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer K" and "Python-urllib" not in seen["headers"]["User-Agent"]
    assert G.PROVIDERS["groq"][1] == "GROQ_API_KEY"


def test_env_file_is_read_without_dotenv_and_shell_wins(tmp_path, monkeypatch):
    import _env
    monkeypatch.setitem(sys.modules, "dotenv", None)                 # as if python-dotenv were not installed
    (tmp_path / ".env").write_text("# comment\nGROQ_API_KEY='abc123'\nexport OTHER_KEY=xyz\nSHELL_WINS=from_file\nbad line\n")
    monkeypatch.chdir(tmp_path)
    for k in ("GROQ_API_KEY", "OTHER_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SHELL_WINS", "from_shell")
    _env.load_env()
    import os
    assert os.environ["GROQ_API_KEY"] == "abc123" and os.environ["OTHER_KEY"] == "xyz" and os.environ["SHELL_WINS"] == "from_shell"


def test_judge_prints_reasons_and_the_controls_it_missed(tmp_path, monkeypatch, capsys):
    def reply(n):
        return '{"correct": "partial", "faithful": true, "reason": "misses the 30 day case"}'
    args, out, calls = _run(tmp_path, monkeypatch, reply)
    J.main(args + ["--model", "judge-x", "--controls"], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert "the judge's reason for each disagreement" in text and "misses the 30 day case" in text
    assert "controls the judge let through" in text and "ctl-claim-" in text      # a claim control graded faithful


def test_number_control_changes_only_real_facts():
    ex = [chunk(1, "grace period is 15 days; 3.0 version; admission 2 hours")]
    base = dict(id="q1", question="q", reference="2 hours and 15 days", cited=ex)
    # citation marker [2] and the version 3.0 come first, but only the fact "15" may be changed
    ctl = J.make_controls([{**base, "answer": "ReAssure 3.0 says [2] the grace is 15 days [1]"}, {**base, "id": "q2", "answer": "x"}])
    num = [(x, k) for x, k in ctl if k == "number"]
    assert len(num) == 1
    assert num[0][0]["answer"] == "ReAssure 3.0 says [2] the grace is 22 days [1]"
    assert num[0][0]["id"].startswith("ctl-number-q1-") and len(num[0][0]["id"].split("-")[-1]) == 6
    # a number that is not in the cited excerpts cannot be a faithful-by-construction fact: no control is made
    ctl = J.make_controls([{**base, "answer": "the grace is 30 days [1]", "reference": "30 days"}, {**base, "id": "q2", "answer": "x"}])
    assert not [1 for _, k in ctl if k == "number"]
    # only markers and versions: nothing to change
    ctl = J.make_controls([{**base, "answer": "see [2] and 3.0"}, {**base, "id": "q2", "answer": "x"}])
    assert not [1 for _, k in ctl if k == "number"]


def test_quality_table_combines_rules_and_judge(tmp_path, monkeypatch, capsys):
    c, a, g = setup(tmp_path)                       # 8 answered answerable, 1 trap answered (wrong), 1 false abstain
    monkeypatch.setitem(G.PROVIDERS, "echo", (lambda m, k, p, **kw: '{"correct": "correct", "faithful": true, "reason": "ok"}', None))
    out, q = tmp_path / "j.jsonl", tmp_path / "q.jsonl"
    J.main(["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--provider", "echo", "--model", "judge-x",
            "--out", str(out), "--pause", "0", "--quality-out", str(q)], sleep=lambda s: None)
    text = capsys.readouterr().out
    assert "answerable questions, graded correct         8/9 = 0.89" in text       # 8 judged correct + 1 false abstain
    assert "trap questions answered correctly (abstained) 0/1" in text
    rows = [json.loads(l) for l in q.read_text().splitlines()]
    how = {r["id"]: r["how"] for r in rows}
    assert how["abs"] == "rule (abstained)" and how["trap"] == "rule" and how["q00"] == "judge" and len(rows) == 10
    assert next(r for r in rows if r["id"] == "trap")["outcome"] == "wrong"


def test_ids_file_restricts_what_is_judged(tmp_path, monkeypatch, capsys):
    c, a, g = setup(tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text("# comment\nq01\nq03\nnot_a_question\ntrap\n")
    calls = []

    def fake(model, key, prompt, **kw):
        calls.append(prompt)
        return '{"correct": "correct", "faithful": true, "reason": "ok"}'
    monkeypatch.setitem(G.PROVIDERS, "echo", (fake, None))
    J.main(["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--provider", "echo", "--model", "judge-x",
            "--ids", str(ids), "--out", str(tmp_path / "j.jsonl"), "--pause", "0"], sleep=lambda s: None)
    out = capsys.readouterr().out
    assert len(calls) == 2                      # q01, q03 only: the trap id has no judgeable answer, the unknown id is ignored
    assert "--ids: 2 of 4 listed questions" in out