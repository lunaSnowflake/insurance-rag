import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import compare_rows as C
import retrieval_eval as R


def test_sign_test_exact():
    assert C.sign_test_p(8, 0) == pytest.approx(2 * 0.5 ** 8)
    assert C.sign_test_p(3, 3) == 1.0
    assert C.sign_test_p(0, 0) == 1.0


def test_interval_contains_mean_and_narrows_with_more_questions():
    small = [1, 0] * 20                      # 40 questions, mean 0.5
    big = [1, 0] * 200                       # 400 questions, mean 0.5
    m1, lo1, hi1 = C.interval(small, C.boot_idx(len(small), 4000, 0))
    m2, lo2, hi2 = C.interval(big, C.boot_idx(len(big), 4000, 0))
    assert lo1 <= m1 <= hi1 and lo2 <= m2 <= hi2
    assert (hi2 - lo2) < (hi1 - lo1)
    assert 0.3 < lo1 < 0.4 and 0.6 < hi1 < 0.7   # about +/- 0.15 at n=40


def test_paired_detects_clear_win_and_ignores_ties():
    a = [1] * 30 + [0] * 10 + [1] * 20       # A wins 10 questions the other loses
    b = [1] * 30 + [1] * 0 + [0] * 10 + [1] * 20
    b[30:40] = [0] * 10
    a2 = list(a); a2[30:40] = [1] * 10
    r = C.paired(a2, b, C.boot_idx(60, 4000, 0), "hit@5")
    assert r["a_only"] == 10 and r["b_only"] == 0 and r["verdict"] == "A better" and r["p"] < 0.01
    same = C.paired(a, a, C.boot_idx(60, 4000, 0), "hit@5")
    assert same["diff"] == 0 and same["verdict"] == "unclear" and same["p"] == 1.0


def test_paired_single_flip_is_not_significant():
    a, b = [1] * 77 + [0], [1] * 78
    r = C.paired(a, b, C.boot_idx(78, 4000, 0), "hit@5")
    assert r["b_only"] == 1 and r["p"] == 1.0 and r["verdict"] in ("unclear", "B better")
    assert r["p"] > 0.05


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _rec(row, qid, hit5, lang="en"):
    d = {"row": row, "id": qid, "type": "lookup", "language": lang, "author": "x", "ngold": "1"}
    for m in C.METRICS:
        d[m] = float(hit5)
    return d


def test_load_resolve_and_mismatched_questions(tmp_path):
    f1, f2 = tmp_path / "p1.jsonl", tmp_path / "p2.jsonl"
    _write(f1, [_rec("A", "q1", 1), _rec("A", "q2", 0, "hinglish"), _rec("B", "q1", 1)])
    _write(f2, [_rec("A", "q1", 1)])
    data, bare = C.load([f1, f2])
    assert C.resolve("B", data, bare) == "p1:B"
    with pytest.raises(SystemExit):
        C.resolve("A", data, bare)                       # exists in both files: must be written p1:A or p2:A
    assert C.resolve("p2:A", data, bare) == "p2:A"
    with pytest.raises(SystemExit):
        C.aligned(data, "p1:A", "p1:B", None)            # q2 missing from B
    ids, ra, rb = C.aligned(data, "p1:A", "p2:A", ["language=en"])
    assert ids == ["q1"]


def test_per_question_records_roundtrip_matches_summary():
    units = R.clause_units([dict(chunk_id=f"d:{i}", doc_id="d", text=("alpha%d " % i) * 20) for i in range(5)])
    retr = R.BM25Retriever(units)
    qs = [dict(id=f"q{i}", type="lookup", language="en", author="x", gold_chunks=[f"d:{i}"], question=f"alpha{i}")
          for i in range(5)]
    per = R.evaluate(retr, qs)
    recs = R.per_question_records("row", per)
    assert len(recs) == 5
    summ = dict((sl, d) for _, sl, d in R.summarise(per, "row"))["all"]
    for m in ("hit@1", "hit@5", "full@5", "mrr", "recall@5"):
        assert np.mean([r[m] for r in recs]) == pytest.approx(summ[m])


def test_vs_base_pairs_each_suffix_row_with_its_own_base(tmp_path, capsys):
    f = tmp_path / "p.jsonl"
    rows = []
    for i in range(6):
        rows += [_rec("x+hybrid", f"q{i}", 0), _rec("x+hybrid+rw", f"q{i}", 1), _rec("x+bm25", f"q{i}", 1),
                 _rec("x+bm25+rw", f"q{i}", 1), _rec("x+bm25+rw+orig", f"q{i}", 1)]
    _write(f, rows)
    C.main(["--perq", str(f), "--vs-base", "+rw", "+rw+orig", "--resamples", "500"])
    out = capsys.readouterr().out
    assert "A = x+hybrid+rw\nB = x+hybrid" in out and "A = x+bm25+rw+orig\nB = x+bm25" in out
    assert "A better" in out