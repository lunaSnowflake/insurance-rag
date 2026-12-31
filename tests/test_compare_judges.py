import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
import compare_judges as C


def write(p, rows, meta=True):
    lines = [json.dumps({"_meta": {"model": "x"}})] if meta else []
    for i, c, f, ok in rows:
        lines.append(json.dumps({"id": i, "correct": c, "faithful": f, "reason": f"r-{i}", "ok": ok}))
    p.write_text("\n".join(lines) + "\n")


def test_kappa_and_sign_test_known_values():
    assert C.kappa(["a", "b"], ["a", "b"]) == 1.0 and C.kappa([], []) is None
    assert abs(C.kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"]) - 0.5) < 1e-9
    assert C.sign_p(0, 0) == 1.0 and abs(C.sign_p(8, 0) - 2 / 256) < 1e-12 and C.sign_p(3, 3) == 1.0


def test_load_skips_meta_controls_and_unparsed(tmp_path):
    p = tmp_path / "j.jsonl"
    write(p, [("q1", "correct", True, True), ("ctl-swap-q1", "wrong", False, True), ("q2", None, None, False)])
    assert set(C.load(p)) == {"q1"}


def test_compare_counts_strictness_and_faithfulness():
    ja = {i: dict(correct=c, faithful=f) for i, c, f in [("q1", "correct", True), ("q2", "correct", True), ("q3", "partial", True), ("q4", "wrong", False), ("q9", "correct", True)]}
    jb = {i: dict(correct=c, faithful=f) for i, c, f in [("q1", "correct", True), ("q2", "partial", False), ("q3", "partial", True), ("q4", "partial", False), ("q7", "wrong", True)]}
    r = C.compare(ja, jb)
    assert r["ids"] == ["q1", "q2", "q3", "q4"] and r["n"] == 4                      # only answers both graded
    assert r["c_agree"] == 0.5 and r["b_stricter"] == 1 and r["a_stricter"] == 1       # q2: B stricter; q4: A stricter
    assert r["f_a_flags"] == 1 and r["f_b_flags"] == 2 and r["f_only_b"] == 1 and r["f_only_a"] == 0
    assert r["bin_agree"] == 0.75                                                      # q2 differs on correct vs not-correct only


def test_main_prints_table_lists_disagreements_and_writes_csv(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(a, [("q1", "correct", True, True), ("q2", "correct", True, True), ("q3", "wrong", False, True)])
    write(b, [("q1", "correct", True, True), ("q2", "partial", False, True), ("q3", "wrong", False, True)])
    ans, gold, out = tmp_path / "ans.jsonl", tmp_path / "g.jsonl", tmp_path / "d.csv"
    ans.write_text(json.dumps({"_meta": {}}) + "\n" + "\n".join(json.dumps({"id": i, "parsed": {"abstain": False, "answer": f"ans {i}"}}) for i in ("q1", "q2", "q3")))
    gold.write_text("\n".join(json.dumps({"id": i, "question": f"Q {i}", "reference_answer": f"ref {i}"}) for i in ("q1", "q2", "q3")))
    C.main(["--judged-a", str(a), "--judged-b", str(b), "--name-a", "gpt", "--name-b", "qwen", "--answers", str(ans), "--golden", str(gold), "--out-csv", str(out)])
    text = capsys.readouterr().out
    assert "3 answers graded by both" in text and "qwen stricter on 1" in text and "1 answers where the judges differ" in text and "q2" in text
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["id"] == "q2" and rows[0]["question"] == "Q q2" and rows[0]["answer"] == "ans q2" and rows[0]["who_is_right"] == ""
    assert rows[0]["correct_qwen"] == "partial" and rows[0]["faithful_qwen"] == "False"


def test_ids_filter_and_errors(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(a, [("q1", "correct", True, True), ("q2", "correct", True, True)])
    write(b, [("q1", "correct", True, True), ("q2", "wrong", True, True)])
    ids = tmp_path / "ids.txt"
    ids.write_text("q1\n")
    C.main(["--judged-a", str(a), "--judged-b", str(b), "--ids", str(ids)])
    with pytest.raises(SystemExit, match="no answer was graded by both"):
        ids.write_text("q9\n")
        C.main(["--judged-a", str(a), "--judged-b", str(b), "--ids", str(ids)])
    with pytest.raises(SystemExit, match="file not found"):
        C.main(["--judged-a", str(tmp_path / "nope.jsonl"), "--judged-b", str(b)])