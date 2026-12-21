import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import make_flip_sample as M


def rec(i, gold, typ="lookup"):
    return {"id": i, "gold_chunks": gold, "type": typ, "question": f"question {i}"}


def ans(abstain, ok=True):
    return {"parsed": {"abstain": abstain, "citations": [], "answer": "x", "parse_ok": ok}, "shown": ["a"]}


def test_choose_new_answers_baseline_and_partial():
    recs = [rec("q1", ["a"]), rec("q2", ["a"]), rec("q3", ["a"]), rec("q4", ["a"], "partial"), rec("q5", []), rec("q6", ["a"], "partial")]
    A = {"q1": ans(True), "q2": ans(False), "q3": ans(False), "q4": ans(True), "q5": ans(True), "q6": ans(False)}
    B = {"q1": ans(False), "q2": ans(False), "q3": ans(True), "q4": ans(False), "q5": ans(False), "q6": ans(False)}
    new, base, partial = M.choose(recs, A, B, n_base=5)
    assert new == ["q1"] and base == ["q2"] and partial == ["q4", "q6"]   # trap q5 and lost answer q3 are in neither list


def test_baseline_is_seeded_and_capped():
    recs = [rec(f"q{i}", ["a"]) for i in range(10)]
    A = {r["id"]: ans(False) for r in recs}
    new, base1, _ = M.choose(recs, A, A, n_base=4, seed=3)
    assert len(base1) == 4 and base1 == M.choose(recs, A, A, n_base=4, seed=3)[1] and new == []