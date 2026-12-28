import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import read_cases as R

CH = lambda i, t: {"chunk_id": i, "text": t}  # noqa: E731
REC = {"id": "q1", "type": "lookup", "language": "en", "question": "wait?", "retrieved": [], "gold_chunks": ["a"],
       "gold_context": [CH("a", "Cataract 24 months."), CH("b", "Hernia 12 months.")]}


def done(answer, cites, abstain=False, ok=True):
    return {"shown": ["a", "b"], "parsed": {"answer": answer, "citations": cites, "abstain": abstain, "parse_ok": ok}}


def test_answered_side_has_grade_and_cited_excerpts():
    s = R.side(REC, done("24 months [1]", [1]), {"q1": {"ok": True, "correct": "wrong", "faithful": False, "reason": "bad"}})
    assert s["state"] == "answered" and s["grade"] == "wrong" and s["faithful"] is False
    assert s["cited"][0][1]["chunk_id"] == "a"


def test_abstained_missing_and_bad_citation_do_not_crash():
    assert R.side(REC, done("", [], abstain=True), {})["state"] == "abstained"
    assert R.side(REC, None, {})["state"] == "missing"
    assert R.side(REC, done("x [9]", [9]), {})["cited"] == []      # citation number outside the shown excerpts is ignored


def test_show_prints_both_sides_and_marks_unjudged():
    a = R.side(REC, done("", [], abstain=True), {})
    b = R.side(REC, done("24 months [1]", [1]), {})
    txt = R.show("q1", REC, "24 months", a, b)
    assert "MODEL A: abstained" in txt and "not judged" in txt and "Cataract 24 months." in txt