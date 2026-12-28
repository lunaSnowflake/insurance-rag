import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import compare_judged as C


def ans(abstain, ok=True):
    return {"parsed": {"abstain": abstain, "parse_ok": ok}}


def jd(grade, ok=True):
    return {"correct": grade, "ok": ok, "faithful": True}


def test_outcome_abstained_graded_and_ungraded():
    assert C.outcome("q1", {"q1": ans(True)}, {}) == "abstained"
    assert C.outcome("q1", {"q1": ans(False)}, {"q1": jd("partial")}) == "partial"
    assert C.outcome("q1", {"q1": ans(False)}, {}) is None            # answered but not graded: left out
    assert C.outcome("q9", {}, {}) is None


def test_compare_pairs_and_skips():
    A = {"q1": ans(True), "q2": ans(False), "q3": ans(False)}
    B = {"q1": ans(False), "q2": ans(False), "q3": ans(False)}
    JA = {"q2": jd("wrong"), "q3": jd("correct")}
    JB = {"q1": jd("correct"), "q2": jd("correct")}
    pairs, skipped = C.compare(["q1", "q2", "q3"], A, JA, B, JB)
    assert pairs == [("q1", "abstained", "correct"), ("q2", "wrong", "correct")] and skipped == ["q3"]


def test_sign_test_exact():
    assert C.sign_test(0, 0) == 1.0
    assert abs(C.sign_test(10, 0) - 2 / 1024) < 1e-9
    assert C.sign_test(5, 5) == 1.0


def test_missing_file_is_an_error_not_an_empty_result(tmp_path):
    import pytest
    f = tmp_path / "x.jsonl"
    f.write_text("")
    with pytest.raises(SystemExit, match="file not found"):
        C.main(["--answers-a", str(f), "--judged-a", str(f), "--answers-b", str(f), "--judged-b", str(tmp_path / "nope.jsonl")])