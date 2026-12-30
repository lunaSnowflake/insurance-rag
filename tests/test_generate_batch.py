import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate_answers as G
import generate_answers_batch as B
import prompts as PR


def chunk(i):
    return dict(chunk_id=f"d:{i}", doc_id="d", insurer="X", plan="P", clause_number=str(i), clause_title="t", page_start=1, page_end=1, text=f"text {i}")


def recs(n):
    return [dict(id=f"q{k:02d}", question=f"question {k}?", type="lookup", language="en", insurer="x", gold_chunks=[f"d:{k}"],
                 retrieved=[chunk(k), chunk(k + 100)], gold_context=[chunk(k)]) for k in range(n)]


def reply_for(prompt, skip=(), bad=()):
    ids = re.findall(r"=== Question id: (\S+) ===", prompt)
    items = []
    for i in ids:
        if i in skip:
            continue
        items.append({"id": i, "abstain": False, "answer": "a [9]" if i in bad else f"answer {i} [1]", "citations": [9] if i in bad else [1]})
    return json.dumps(items)


def test_batch_prompt_keeps_the_rules_of_v1_word_for_word_and_numbers_each_block():
    rules_v1 = PR.ANSWER_V1[PR.ANSWER_V1.index("Rules:"):PR.ANSWER_V1.index("Return exactly one JSON object")]
    assert rules_v1 in PR.ANSWER_BATCH_V1
    rs = recs(3)
    p = B.build_prompt([B.build_block(r, r["retrieved"]) for r in rs])
    assert "There are 3 questions below." in p and p.count("=== Question id:") == 3 and p.count("[1] X P") == 3 and p.rstrip().endswith("JSON list:")
    assert "{n}" not in p and "{blocks}" not in p


def test_parse_batch_isolates_each_question():
    n = {"a": 2, "b": 2, "c": 2}
    good = json.dumps([{"id": "a", "abstain": False, "answer": "x [1]", "citations": [1]}, {"id": "b", "abstain": True, "answer": "no", "citations": []},
                       {"id": "zzz", "abstain": True, "answer": "extra", "citations": []}, {"id": "c", "abstain": "maybe", "answer": 3}])
    out = B.parse_batch("```json\n" + good + "\n```", n)
    assert out["a"]["parse_ok"] and out["a"]["citations"] == [1] and out["b"]["abstain"] is True
    assert not out["c"]["parse_ok"] and "zzz" not in out                       # a malformed object hurts only its own question
    assert B.parse_batch("not json", n) == {} and B.parse_batch('{"id": "a"}', n) == {}
    dup = json.dumps([{"id": "a", "abstain": True, "answer": "first", "citations": []}, {"id": "a", "abstain": False, "answer": "second", "citations": [1]}])
    assert B.parse_batch(dup, n)["a"]["answer"] == "first"
    bad_cite = B.parse_batch(json.dumps([{"id": "a", "abstain": False, "answer": "x", "citations": [1, 7]}]), n)["a"]
    assert bad_cite["citations"] == [1] and bad_cite["bad_citations"] == [7]  # citation numbers are checked against that question's own excerpts


def test_answer_batch_one_call_and_retry_of_only_the_missing_question():
    calls = []

    def call(prompt):
        calls.append(prompt)
        return reply_for(prompt, skip=("q01",) if len(calls) == 1 else ())
    got, log = B.answer_batch(recs(3), "retrieved", call, fmt_retries=2)
    assert set(got) == {"q00", "q01", "q02"} and all(v[0]["parse_ok"] for v in got.values())
    assert len(calls) == 2 and calls[1].count("=== Question id:") == 1 and "q01" in calls[1]    # only the missing one is asked again
    assert got["q00"][2] == 1 and got["q01"][2] == 2 and [x[0] for x in log] == [3, 1]


def test_answer_batch_gives_up_after_the_retries_and_records_the_failure():
    got, log = B.answer_batch(recs(2), "retrieved", lambda p: reply_for(p, skip=("q01",)), fmt_retries=1)
    assert got["q00"][0]["parse_ok"] and not got["q01"][0]["parse_ok"] and len(log) == 2


def test_truncated_batch_is_split_in_halves_and_a_single_question_raises():
    seen = []

    def call(prompt):
        n = prompt.count("=== Question id:")
        seen.append(n)
        if n > 2:
            raise G.Truncated("cut")
        return reply_for(prompt)
    got, log = B.answer_batch(recs(5), "retrieved", call, fmt_retries=1)
    assert len(got) == 5 and all(v[0]["parse_ok"] for v in got.values()) and seen[0] == 5 and max(seen[1:]) <= 3
    with pytest.raises(G.Truncated):
        B.answer_batch(recs(1), "retrieved", lambda p: (_ for _ in ()).throw(G.Truncated("cut")), fmt_retries=1)


def setup(tmp_path, n=5):
    c = tmp_path / "c.jsonl"
    c.write_text(json.dumps({"_meta": {"split": "dev", "pipeline": "x"}}) + "\n" + "\n".join(json.dumps(r) for r in recs(n)))
    return c


def test_main_end_to_end_resume_limit_and_same_fields_as_generate_answers(tmp_path, monkeypatch, capsys):
    c, out = setup(tmp_path), tmp_path / "o.jsonl"
    log = []
    monkeypatch.setitem(G.PROVIDERS, "echo", (lambda m, k, p, **kw: (log.append(p), reply_for(p))[1], None))
    args = ["--contexts", str(c), "--provider", "echo", "--batch-size", "2", "--out", str(out), "--pause", "0"]
    B.main(args + ["--limit", "3"], sleep=lambda s: None)
    assert len(log) == 2 and len(G.load_answers(out)[1]) == 3                       # 3 questions = batches of 2 + 1
    B.main(args, sleep=lambda s: None)
    assert len(log) == 3 and len(G.load_answers(out)[1]) == 5                       # resumed: only the remaining 2 questions, one call
    meta, done = G.load_answers(out)
    assert meta["batch_size"] == 2 and meta["prompt_version"] == "batch-v1" and meta["prompt_id"] == B.PROMPT_ID
    d = done["q00"]
    for k in ("id", "raw", "parsed", "shown", "ms", "batch", "batch_n", "attempts"):
        assert k in d
    assert d["shown"] == ["d:0", "d:100"] and d["parsed"]["parse_ok"] and d["batch_n"] == 2
    s = G.score(recs(5)[0], recs(5)[0]["retrieved"], d["parsed"])                    # downstream scoring works on these records
    assert s["abstained"] is False and s["cite_hit"] is True
    assert "5 answers from 3 calls" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="batch_size"):
        B.main(["--contexts", str(c), "--provider", "echo", "--batch-size", "3", "--out", str(out)])
    with pytest.raises(SystemExit, match="at least 2"):
        B.main(["--contexts", str(c), "--provider", "echo", "--batch-size", "1", "--out", str(tmp_path / "x.jsonl")])


def test_ids_file_and_test_split_guard(tmp_path, monkeypatch):
    c = setup(tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text("# comment\nq01\nq03\n")
    monkeypatch.setitem(G.PROVIDERS, "echo", (lambda m, k, p, **kw: reply_for(p), None))
    out = tmp_path / "o.jsonl"
    B.main(["--contexts", str(c), "--provider", "echo", "--batch-size", "2", "--ids", str(ids), "--out", str(out), "--pause", "0"], sleep=lambda s: None)
    assert set(G.load_answers(out)[1]) == {"q01", "q03"}
    t = tmp_path / "t.jsonl"
    t.write_text(json.dumps({"_meta": {"split": "test"}}) + "\n")
    with pytest.raises(SystemExit, match="refusing"):
        B.main(["--contexts", str(t), "--provider", "echo", "--batch-size", "2", "--out", str(tmp_path / "y.jsonl")])


def test_generate_answers_batch_size_switch(tmp_path, monkeypatch):
    c = setup(tmp_path, 4)
    calls = []
    monkeypatch.setitem(G.PROVIDERS, "echo", (lambda m, k, p, **kw: (calls.append(p.count("=== Question id:")), reply_for(p))[1], None))
    base = ["--contexts", str(c), "--provider", "echo", "--pause", "0"]
    G.main(base + ["--batch-size", "2", "--out", str(tmp_path / "b.jsonl")], sleep=lambda s: None)
    meta, done = G.load_answers(tmp_path / "b.jsonl")
    assert calls == [2, 2] and meta["batch_size"] == 2 and len(done) == 4                    # batch mode: 2 calls of 2 questions
    with pytest.raises(SystemExit, match="does not work with --prompt v2"):
        G.main(base + ["--batch-size", "2", "--prompt", "v2", "--out", str(tmp_path / "x.jsonl")])
    with pytest.raises(SystemExit, match="use a new --out file"):                                 # an old one-per-call file is never continued in batch mode
        o = tmp_path / "single.jsonl"
        G.main(base + ["--out", str(o)], sleep=lambda s: None)
        G.main(base + ["--batch-size", "2", "--out", str(o)], sleep=lambda s: None)
    calls.clear()
    G.main(base + ["--batch-size", "1", "--out", str(tmp_path / "one.jsonl")], sleep=lambda s: None)
    assert calls and set(calls) == {0}                                              # --batch-size 1: one question per call, as before