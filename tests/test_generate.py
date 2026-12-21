import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT / "rag"))
sys.path.insert(0, str(ROOT / "eval"))
import build_contexts as B
import generate_answers as G

CH = [dict(chunk_id="d:1", doc_id="d", insurer="Niva Bupa", plan="ReAssure 3.0", clause_number="2.1.15",
           clause_title="Grace Period", page_start=5, page_end=5, text="15 days for monthly premium."),
      dict(chunk_id="d:2", doc_id="d", insurer="Niva Bupa", plan="ReAssure 3.0", clause_number="3.1",
           clause_title="Waiting", page_start=9, page_end=9, text="Pre-existing diseases: 36 months.")]


def rec(gold=("d:1",), qid="q1", typ="lookup"):
    return dict(id=qid, question="grace kitna?", type=typ, language="hinglish", insurer="niva",
                gold_chunks=list(gold), retrieved=CH, gold_context=[c for c in CH if c["chunk_id"] in gold])


def test_prompt_shows_numbered_excerpts_and_question_only():
    p = G.build_prompt("grace kitna?", CH)
    assert "[1] Niva Bupa ReAssure 3.0 | clause 2.1.15 | Grace Period | page 5" in p and "[2] Niva Bupa" in p
    assert "15 days for monthly premium." in p and p.rstrip().endswith("JSON:") and "grace kitna?" in p
    assert "d:1" not in p and "reference" not in p.lower() and "gold" not in p.lower()   # no ids, no answers, no labels
    assert "(no excerpts were found)" in G.build_prompt("x?", [])
    assert len(G.PROMPT_ID) == 8


@pytest.mark.parametrize("text,abstain,cites,bad,ok", [
    ('{"abstain": false, "answer": "15 din [1]", "citations": [1]}', False, [1], [], True),
    ('```json\n{"abstain": false, "answer": "a", "citations": [2, 1, 1]}\n```', False, [1, 2], [], True),
    ('Sure! {"abstain": false, "answer": "a", "citations": [1, 7]} done', False, [1], [7], True),
    ('{"abstain": true, "answer": "policy mein nahi hai", "citations": []}', True, [], [], True),
    ('{"abstain": false, "answer": "a", "citations": ["1", true, 0]}', False, [], [0, "1", True][:1] + ["1", "True"], True),
    ("I think the answer is 15 days", False, [], [], False),
    ('{"answer": "a"}', False, [], [], False),
    ("", False, [], [], False),
])
def test_parse_answer_never_raises_and_flags_bad_replies(text, abstain, cites, bad, ok):
    p = G.parse_answer(text, 2)
    assert p["parse_ok"] is ok and p["abstain"] is abstain and p["citations"] == cites
    if ok:
        assert sorted(map(str, p["bad_citations"])) == sorted(map(str, bad))


def test_score_blames_retrieval_or_generation_correctly():
    r = rec(("d:1",))
    good = G.score(r, CH, G.parse_answer('{"abstain": false, "answer": "a [1]", "citations": [1]}', 2))
    assert good["cite_hit"] and good["cite_full"] and good["context_has_gold"] and not good["uncited"]
    wrong_cite = G.score(r, CH, G.parse_answer('{"abstain": false, "answer": "a [2]", "citations": [2]}', 2))
    assert wrong_cite["cite_hit"] is False and wrong_cite["context_has_gold"]
    uncited = G.score(r, CH, G.parse_answer('{"abstain": false, "answer": "a", "citations": []}', 2))
    assert uncited["uncited"]
    abst = G.score(r, CH, G.parse_answer('{"abstain": true, "answer": "n", "citations": []}', 2))
    assert abst["abstained"] and abst["cite_hit"] is None
    miss = G.score(rec(("d:9",)), CH, G.parse_answer('{"abstain": true, "answer": "n", "citations": []}', 2))
    assert miss["context_has_gold"] is False                               # retrieval's fault, not the model's
    trap = G.score(rec((), "q2", "no_answer"), CH, G.parse_answer('{"abstain": false, "answer": "a [1]", "citations": [1]}', 2))
    assert trap["answerable"] is False and trap["abstained"] is False and trap["cite_hit"] is None
    inv = G.score(r, CH, G.parse_answer('{"abstain": false, "answer": "a", "citations": [1, 5]}', 2))
    assert inv["n_bad_citations"] == 1


def test_summary_splits_false_abstain_by_whether_gold_was_shown():
    S = [G.score(rec(("d:1",), "a"), CH, G.parse_answer('{"abstain": true, "answer": "n", "citations": []}', 2)),
         G.score(rec(("d:9",), "b"), CH, G.parse_answer('{"abstain": true, "answer": "n", "citations": []}', 2)),
         G.score(rec((), "c", "no_answer"), CH, G.parse_answer('{"abstain": true, "answer": "n", "citations": []}', 2))]
    s = G.summarise(S)
    assert s["abstain_on_trap"] == (1.0, 1) and s["false_abstain_all"] == (1.0, 2)
    assert s["false_abstain_gold_shown"] == (1.0, 1) and s["false_abstain_gold_missing"] == (1.0, 1)


def test_gold_context_mode_keeps_retrieved_for_trap_questions():
    assert G.chunks_for(rec(("d:2",)), "gold")[0]["chunk_id"] == "d:2"
    assert G.chunks_for(rec(("d:2",)), "retrieved") == CH
    assert G.chunks_for(rec((), "t", "no_answer"), "gold") == CH


def _ctx(tmp_path, split="dev"):
    p = tmp_path / "ctx.jsonl"
    p.write_text(json.dumps({"_meta": {"split": split, "pipeline": "p"}}) + "\n"
                 + json.dumps(rec(("d:1",), "q1")) + "\n"
                 + json.dumps({**rec((), "q2", "no_answer"), "retrieved": []}) + "\n")
    return p


def test_script_end_to_end_resume_and_refusals(tmp_path, capsys):
    ctx, out = _ctx(tmp_path), tmp_path / "ans.jsonl"
    args = ["--contexts", str(ctx), "--provider", "echo", "--out", str(out), "--pause", "0"]
    G.main(args + ["--limit", "1"], sleep=lambda s: None)
    G.main(args, sleep=lambda s: None)                                   # resumes: only q2 is new
    meta, done = G.load_answers(out)
    assert set(done) == {"q1", "q2"} and meta["prompt_id"] == G.PROMPT_ID and meta["context"] == "retrieved"
    assert done["q1"]["shown"] == ["d:1", "d:2"] and done["q2"]["parsed"]["abstain"] is True
    text = capsys.readouterr().out
    assert "abstained on trap questions" in text and "1.00 (of 1)" in text
    with pytest.raises(SystemExit, match="use a new --out"):
        G.main(args + ["--context", "gold"], sleep=lambda s: None)
    with pytest.raises(SystemExit, match="--model is required"):
        G.main(["--contexts", str(ctx), "--provider", "gemini", "--out", str(tmp_path / "x.jsonl")])
    with pytest.raises(SystemExit, match="allow-test"):
        G.main(["--contexts", str(_ctx(tmp_path, "test")), "--provider", "echo", "--out", str(tmp_path / "y.jsonl")])


def test_script_stops_with_resume_hint(tmp_path, monkeypatch):
    calls = []

    def flaky(model, key, prompt, **kw):
        calls.append(1)
        if len(calls) >= 2:
            raise RuntimeError("HTTP 429 quota")
        return G.call_echo(model, key, prompt)
    monkeypatch.setitem(G.PROVIDERS, "echo", (flaky, None))
    out = tmp_path / "a.jsonl"
    with pytest.raises(SystemExit, match="run the same command again to resume"):
        G.main(["--contexts", str(_ctx(tmp_path)), "--provider", "echo", "--out", str(out), "--pause", "0"], sleep=lambda s: None)
    assert set(G.load_answers(out)[1]) == {"q1"}


def test_build_contexts_keeps_trap_questions_and_gold(tmp_path):
    chunks = tmp_path / "c.jsonl"
    chunks.write_text("\n".join(json.dumps(dict(chunk_id=f"d:{i}", doc_id="d", insurer="X", plan="P", clause_number=str(i),
                                                clause_title="t", page_start=1, page_end=1, text=t))
                                for i, t in enumerate(["free look period thirty days", "grace period premium monthly",
                                                        "waiting period illness"])))
    gold = tmp_path / "g.jsonl"
    gold.write_text("\n".join(json.dumps(x) for x in [
        dict(id="q1", split="dev", question="grace period premium?", language="en", type="lookup", insurer="x",
             gold_chunks=["d:1"], verified_by_human=True),
        dict(id="q2", split="dev", question="claim settlement ratio?", language="en", type="no_answer", insurer="x",
             gold_chunks=[], verified_by_human=True),
        dict(id="q3", split="test", question="other?", language="en", type="lookup", insurer="x",
             gold_chunks=["d:0"], verified_by_human=True)]))
    out = tmp_path / "ctx.jsonl"
    B.main(["--chunks", str(chunks), "--golden", str(gold), "--embedder", "hash", "--reranker", "hash",
            "--pool", "3", "--top", "2", "--out", str(out)])
    meta, recs = G.load_contexts(out)
    assert meta["split"] == "dev" and [r["id"] for r in recs] == ["q1", "q2"]          # test split excluded
    assert recs[0]["retrieved"][0]["chunk_id"] == "d:1" and len(recs[0]["retrieved"]) == 2
    assert recs[0]["gold_context"][0]["chunk_id"] == "d:1" and recs[1]["gold_context"] == []
    with pytest.raises(SystemExit, match="allow-test"):
        B.main(["--chunks", str(chunks), "--golden", str(gold), "--split", "test", "--embedder", "hash",
                "--reranker", "hash", "--out", str(tmp_path / "t.jsonl")])


def test_truncated_reply_is_an_error_not_an_answer(monkeypatch):
    def fake(url, headers, body, **kw):
        fake.body = body
        return {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"abst'}]}}]}
    monkeypatch.setattr(G, "post_json", fake)
    with pytest.raises(G.Truncated, match="raise --max-tokens"):
        G.call_gemini("m", "k", "p", max_tokens=123, sleep=lambda s: None)
    assert fake.body["generationConfig"]["maxOutputTokens"] == 123
    monkeypatch.setattr(G, "post_json", lambda *a, **k: {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "{"}]})
    with pytest.raises(G.Truncated):
        G.call_anthropic("m", "k", "p", max_tokens=5)


def test_retry_failed_redoes_only_cut_off_replies(tmp_path):
    ctx, out = _ctx(tmp_path), tmp_path / "ans.jsonl"
    args = ["--contexts", str(ctx), "--provider", "echo", "--out", str(out), "--pause", "0"]
    G.main(args, sleep=lambda s: None)
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    for d in lines[1:]:
        if d["id"] == "q1":
            d["parsed"]["parse_ok"], d["raw"] = False, '{"abst'
    out.write_text("\n".join(json.dumps(d) for d in lines) + "\n")
    G.main(args + ["--retry-failed"], sleep=lambda s: None)
    meta, done = G.load_answers(out)
    assert done["q1"]["parsed"]["parse_ok"] and set(done) == {"q1", "q2"} and meta["prompt_id"] == G.PROMPT_ID
    assert len([l for l in out.read_text().splitlines() if l.strip()]) == 3         # meta + 2 answers, no duplicates


def test_invalid_json_is_retried_then_recorded_with_finish_reason(tmp_path, monkeypatch):
    calls = []

    def flaky(model, key, prompt, **kw):
        calls.append(1)
        G.LAST["finish"] = "OTHER" if len(calls) < 3 else "STOP"
        return '{"abstain": false, "ans' if len(calls) < 3 else G.call_echo(model, key, prompt)
    monkeypatch.setitem(G.PROVIDERS, "echo", (flaky, None))
    out = tmp_path / "a.jsonl"
    G.main(["--contexts", str(_ctx(tmp_path)), "--provider", "echo", "--out", str(out), "--pause", "0", "--limit", "1"],
           sleep=lambda s: None)
    d = G.load_answers(out)[1]["q1"]
    assert d["parsed"]["parse_ok"] and d["attempts"] == 3 and d["finish"] == "STOP" and len(calls) == 3
    calls.clear()
    out2 = tmp_path / "b.jsonl"
    G.main(["--contexts", str(_ctx(tmp_path)), "--provider", "echo", "--out", str(out2), "--pause", "0", "--limit", "1",
            "--format-retries", "0"], sleep=lambda s: None)
    d = G.load_answers(out2)[1]["q1"]
    assert d["parsed"]["parse_ok"] is False and d["attempts"] == 1 and d["finish"] == "OTHER"