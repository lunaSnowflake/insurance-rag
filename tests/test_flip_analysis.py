import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import flip_analysis as F


def rec(i, gold, typ="lookup"):
    return {"id": i, "gold_chunks": gold, "type": typ}


def ans(abstain, cites=(), shown=("a", "b"), ok=True):
    return {"parsed": {"abstain": abstain, "citations": list(cites), "answer": "x", "parse_ok": ok}, "shown": list(shown)}


def test_flips_by_group():
    recs = [rec("q1", ["a"]), rec("q2", ["a"], "partial"), rec("q3", []), rec("q4", ["a"]), rec("q5", []), rec("q6", ["a"])]
    A = {"q1": ans(True), "q2": ans(True), "q3": ans(True), "q4": ans(False), "q5": ans(True), "q6": ans(False, ok=False)}
    B = {"q1": ans(False), "q2": ans(False), "q3": ans(False), "q4": ans(True), "q5": ans(True), "q6": ans(False)}
    out, skipped = F.flips(recs, A, B)
    assert out["answerable"]["to_answer"] == ["q1"] and out["answerable"]["to_abstain"] == ["q4"]
    assert out["partial"]["to_answer"] == ["q2"]
    assert out["trap"]["to_answer"] == ["q3"] and out["trap"]["same_abstain"] == ["q5"]
    assert skipped == ["q6"]


def test_cite_change_counts_gold_chunks_cited():
    recs = [rec("q1", ["a", "b"]), rec("q2", ["a"])]
    A = {"q1": ans(False, [1]), "q2": ans(False, [1])}
    B = {"q1": ans(False, [1, 2]), "q2": ans(False, [2])}
    assert F.cite_change(recs, A, B, ["q1", "q2"]) == (1, 1, 0)