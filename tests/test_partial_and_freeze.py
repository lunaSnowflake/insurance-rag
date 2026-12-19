import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rag"))
sys.path.insert(0, str(ROOT / "src" / "eval"))
import freeze_golden as F
import generate_answers as G
import judge_answers as J


def rec(i, typ, gold):
    return {"id": i, "type": typ, "language": "en", "gold_chunks": gold, "question": "q"}


def parsed(abstain, cites=(1,)):
    return {"abstain": abstain, "answer": "a", "citations": [] if abstain else list(cites), "bad_citations": [], "parse_ok": True}


SHOWN = [{"chunk_id": "d:1"}, {"chunk_id": "d:2"}]


def test_partial_questions_are_kept_out_of_the_headline_numbers():
    sc = [G.score(rec("a", "lookup", ["d:1"]), SHOWN, parsed(False)),
          G.score(rec("b", "no_answer", []), SHOWN, parsed(True)),
          G.score(rec("p1", "partial", ["d:1"]), SHOWN, parsed(True)),     # flat abstain on a partial: a miss, not a "false abstain"
          G.score(rec("p2", "partial", ["d:1"]), SHOWN, parsed(False))]
    s = G.summarise(sc)
    assert (s["n_answerable"], s["n_trap"], s["n_partial"]) == (1, 1, 2)
    assert s["false_abstain_all"] == (0.0, 1)          # the partial abstain does not count here
    assert s["abstain_on_trap"] == (1.0, 1)
    assert s["partial_abstained"] == (0.5, 2)


def test_quality_table_reports_partial_separately(capsys):
    recs = [rec("a", "lookup", ["d:1"]), rec("p1", "partial", ["d:1"]), rec("p2", "partial", ["d:1"]), rec("t", "no_answer", [])]
    answers = {"a": {"parsed": parsed(False)}, "p1": {"parsed": parsed(True)}, "p2": {"parsed": parsed(False)}, "t": {"parsed": parsed(True)}}
    judged = {"a": {"ok": True, "correct": "correct", "faithful": True}, "p2": {"ok": True, "correct": "correct", "faithful": True}}
    rows, un = J.quality_table(recs, answers, judged)
    by = {r["id"]: r for r in rows}
    assert un == 0
    assert by["p1"]["outcome"] == "wrong" and by["p1"]["partial"] and not by["p1"]["answerable"]
    assert by["p2"]["outcome"] == "correct" and not by["p2"]["answerable"]
    assert by["t"]["outcome"] == "correct" and not by["t"]["partial"]
    J.print_quality(rows, un, "x")
    out = capsys.readouterr().out
    assert "partly answerable, graded correct            1/2" in out
    assert "answerable questions, graded correct         1/1" in out


def test_freeze_converts_and_drops_pending(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("id,split,question,language,type,difficulty,insurer,gold_chunks,reference_answer,author,verified_by_human,chunk_label_confidence\n"
                 'q1,dev,"two\nlines?",en,lookup,easy,niva,a:1; b:2,ans,user_draft,TRUE,high\n'
                 "q2,dev,x,en,lookup,easy,niva,,,forum_draft,FALSE,pending\n", encoding="utf-8")
    out = tmp_path / "g.jsonl"
    F.main(["--csv", str(p), "--out", str(out)])
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["gold_chunks"] == ["a:1", "b:2"] and rows[0]["verified_by_human"] is True
    assert rows[0]["question"] == "two\nlines?"
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert meta["rows"] == 1 and len(meta["sha256"]) == 64 and meta["by_type"] == {"lookup": 1}


def test_prompt_versions_differ_only_where_intended_and_v1_id_is_unchanged():
    assert G.PROMPT_IDS["v1"] == G.PROMPT_ID == "72a9695b"          # earlier result files carry this id
    assert G.PROMPT_IDS["v2"] != G.PROMPT_IDS["v1"]
    ch = [{"chunk_id": "d:1", "text": "T", "insurer": "X", "plan": "P", "clause_number": "1", "clause_title": "t", "page_start": 1}]
    p1, p2 = G.build_prompt("why?", ch, "v1"), G.build_prompt("why?", ch, "v2")
    for p in (p1, p2):
        assert "Question: why?" in p and "[1] X P | clause 1 | t | page 1" in p and p.rstrip().endswith("JSON:")
    assert "Abstain only if no excerpt says anything relevant" in p2 and "Abstain only if" not in p1
    # rules 1, 2 and 4-7 are the same text in both versions
    tail = lambda t: t[t.index("4. Reply in the language"):]
    head = lambda t: t[:t.index("3. ")]
    assert tail(G.PROMPT) == tail(G.PROMPT_V2) and head(G.PROMPT) == head(G.PROMPT_V2)


def test_sync_types_changes_only_the_type_and_refuses_stale_files(tmp_path):
    import sync_types as S
    gold = tmp_path / "g.jsonl"
    ctx = tmp_path / "c.jsonl"
    g = [{"id": "q1", "type": "partial", "question": "a", "gold_chunks": ["d:1"]}, {"id": "q2", "type": "lookup", "question": "b", "gold_chunks": ["d:2"]}]
    gold.write_text("\n".join(json.dumps(x) for x in g), encoding="utf-8")
    c = [{"_meta": {"split": "dev"}}, {"id": "q1", "type": "lookup", "question": "a", "gold_chunks": ["d:1"], "retrieved": [1]},
         {"id": "q2", "type": "lookup", "question": "b", "gold_chunks": ["d:2"], "retrieved": [2]}]
    ctx.write_text("\n".join(json.dumps(x) for x in c), encoding="utf-8")
    assert S.sync(ctx, gold) == [("q1", "lookup", "partial")]
    out = [json.loads(l) for l in ctx.read_text().splitlines()]
    assert out[0] == {"_meta": {"split": "dev"}} and out[1]["type"] == "partial" and out[1]["retrieved"] == [1]
    g[1]["gold_chunks"] = ["d:9"]
    gold.write_text("\n".join(json.dumps(x) for x in g), encoding="utf-8")
    try:
        S.sync(ctx, gold)
        assert False
    except SystemExit as e:
        assert "re-run build_contexts" in str(e)