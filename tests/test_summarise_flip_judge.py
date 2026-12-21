import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import summarise_flip_judge as S


def a(abstain, shown=("g1",)):
    return {"parsed": {"abstain": abstain}, "shown": list(shown)}


def test_groups_split_new_by_gold_in_context_and_baseline():
    recs = [{"id": i, "gold_chunks": ["g1"]} for i in ("q1", "q2", "q3")]
    new = {"q1": a(False, ["g1"]), "q2": a(False, ["x"]), "q3": a(False)}
    old = {"q1": a(True), "q2": a(True), "q3": a(False)}
    g = S.groups(recs, new, old, ["q1", "q2", "q3"])
    assert g["NEW, gold chunk in context"] == ["q1"]
    assert g["NEW, gold chunk NOT in context"] == ["q2"]
    assert g["BASELINE (answered by both)"] == ["q3"]


def test_tally_counts_grades_and_faithful():
    j = {"q1": {"ok": True, "correct": "correct", "faithful": True}, "q2": {"ok": True, "correct": "wrong", "faithful": False},
         "q3": {"ok": False, "correct": "correct", "faithful": True}}
    t = S.tally(["q1", "q2", "q3"], j)
    assert t == {"n": 2, "correct": 1, "partial": 0, "wrong": 1, "faithful": 1}