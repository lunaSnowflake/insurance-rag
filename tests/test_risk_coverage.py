import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
import risk_coverage as RC


def test_auroc_and_aurc_known_values():
    assert RC.auroc([3, 4], [1, 2]) == 1.0 and RC.auroc([1, 2], [3, 4]) == 0.0 and RC.auroc([1], [1]) == 0.5 and RC.auroc([], [1]) is None
    assert RC.aurc([0, 0, 1, 1]) == pytest.approx((0 + 0 + 1 / 3 + 2 / 4) / 4) and RC.aurc([]) is None
    assert RC.aurc([0, 0, 0, 1]) < RC.aurc([1, 0, 0, 0])             # errors last is better than errors first
    a, lo, hi = RC.auroc_ci([(s, s > 5) for s in range(12)])
    assert a == 1.0 and lo == 1.0 and hi == 1.0 and RC.auroc_ci([(1, True)]) == (None, None, None)


def make(tmp, n=20):
    gold, ans, jud, tr = [], [], [], []
    for k in range(n):
        i = f"q{k:02d}"
        typ = "partial" if k == 0 else "lookup"
        gc = [] if k >= n - 4 else ["d:1"]
        gold.append({"id": i, "split": "dev", "type": typ, "gold_chunks": gc})
        abst = k in (3, 4) or (k >= n - 4 and k != n - 1)             # two answerable abstained; three of four traps abstained
        ans.append({"id": i, "parsed": {"parse_ok": True, "abstain": abst, "answer": "x", "citations": [1]}})
        if not abst and gc and typ != "partial":
            jud.append({"id": i, "correct": "correct" if k >= 10 else "wrong", "faithful": True, "ok": True})
        tr.append({"id": i, "pool_scores": [0.1 * k, 0.05 * k]})      # higher k = higher score; k >= 10 are the correct ones
    gold.append({"id": "t1", "split": "test", "type": "lookup", "gold_chunks": ["d:1"]})
    d = {}
    for name, rows in (("g", gold), ("a", ans), ("j", jud), ("t", tr)):
        p = tmp / f"{name}.jsonl"
        p.write_text(json.dumps({"_meta": {}}) + "\n" + "\n".join(json.dumps(r) for r in rows))
        d[name] = p
    return d


def test_build_counts_groups_and_leaves_out_what_it_should(tmp_path):
    d = make(tmp_path)
    _, g = RC.load_jsonl(d["g"]); _, a = RC.load_jsonl(d["a"]); _, j = RC.load_jsonl(d["j"]); _, t = RC.load_jsonl(d["t"])
    rows, left = RC.build(g, a, j, t)
    assert left["partial"] == 1 and left["other_split"] == 1 and left["unjudged"] == 0
    assert sum(r["group"] == "trap" for r in rows) == 4 and sum(r["group"] == "answerable" for r in rows) == 15
    assert [r["outcome"] for r in rows if r["id"] == "q19"] == ["trap_answered"] and [r["outcome"] for r in rows if r["id"] == "q03"] == ["abstain"]
    del j["q10"]
    _, left2 = RC.build(g, a, j, t)
    assert left2["unjudged"] == 1


def test_gate_table_keeps_the_most_confident_and_cuts_wrong_answers(tmp_path):
    d = make(tmp_path)
    _, g = RC.load_jsonl(d["g"]); _, a = RC.load_jsonl(d["a"]); _, j = RC.load_jsonl(d["j"]); _, t = RC.load_jsonl(d["t"])
    rows, _ = RC.build(g, a, j, t)
    tab = {x["keep"]: x for x in RC.gate_table(rows, "rerank_top1", 15, 4)}
    assert tab[1.0]["answers"] == 13 and tab[1.0]["traps_answered"] == 1                         # all answered answerable (13) and the one answered trap
    assert tab[0.5]["correct"] > tab[1.0]["correct"]                                              # top scores are the correct ones
    assert tab[0.5]["coverage"] < tab[1.0]["coverage"] and tab[0.5]["wrong"] < tab[1.0]["wrong"]


def test_main_prints_everything_and_guards_the_test_split(tmp_path, capsys):
    d = make(tmp_path)
    out = tmp_path / "o.csv"
    RC.main(["--golden", str(d["g"]), "--answers", str(d["a"]), "--judged", str(d["j"]), "--trace", str(d["t"]), "--out-csv", str(out)])
    text = capsys.readouterr().out
    assert "baseline (the model's own abstain)" in text and "signal rerank_top1" in text and "AUROC 1.00" in text and "perfect order" in text
    assert out.exists() and out.read_text().startswith("signal,keep_share")
    with pytest.raises(SystemExit, match="refusing the test split"):
        RC.main(["--golden", str(d["g"]), "--answers", str(d["a"]), "--judged", str(d["j"]), "--trace", str(d["t"]), "--split", "test"])
    with pytest.raises(SystemExit, match="file not found"):
        RC.main(["--golden", str(tmp_path / "no"), "--answers", str(d["a"]), "--judged", str(d["j"]), "--trace", str(d["t"])])