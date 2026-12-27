import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import generate_answers as G
import make_model_sample as M


def rec(i, lang, typ, gold=("a",)):
    return {"id": i, "language": lang, "type": typ, "gold_chunks": list(gold), "question": "q", "retrieved": [], "gold_context": []}


def test_sample_is_stratified_seeded_and_skips_partial_and_trap():
    recs = [rec(f"a{i}", "en", "lookup") for i in range(10)] + [rec(f"b{i}", "hinglish", "table") for i in range(10)]
    recs += [rec("p1", "en", "partial"), rec("t1", "en", "no_answer", gold=())]
    s = M.sample(recs, 6)
    assert len(s) == 6 and s == M.sample(recs, 6)
    assert sum(i.startswith("a") for i in s) == 3 and sum(i.startswith("b") for i in s) == 3
    assert "p1" not in s and "t1" not in s


def test_generate_answers_ids_filter(tmp_path, capsys):
    c = tmp_path / "c.jsonl"
    rs = [rec("q1", "en", "lookup"), rec("q2", "en", "lookup")]
    rs[0]["retrieved"] = rs[0]["gold_context"] = [{"chunk_id": "d:1", "text": "grace period thirty days", "plan": "P", "insurer": "X"}]
    rs[1]["retrieved"] = rs[1]["gold_context"] = rs[0]["retrieved"]
    c.write_text(json.dumps({"_meta": {"split": "dev"}}) + "\n" + "\n".join(json.dumps(r) for r in rs))
    ids = tmp_path / "ids.txt"
    ids.write_text("# c\nq2\n")
    out = tmp_path / "a.jsonl"
    G.main(["--contexts", str(c), "--provider", "echo", "--out", str(out), "--ids", str(ids), "--pause", "0"], sleep=lambda s: None)
    assert set(G.load_answers(out)[1]) == {"q2"}
    assert "--ids: 1 of 1" in capsys.readouterr().out