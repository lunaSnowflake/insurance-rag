import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
import failure_attribution as FA


def test_state():
    assert FA.state(["a", "b"], ["a", "b", "c"]) == "all" and FA.state(["a", "b"], ["a"]) == "some" and FA.state(["a"], ["z"]) == "none"


def test_main_cross_tab(tmp_path, capsys):
    def w(n, rows):
        p = tmp_path / n; p.write_text("\n".join(json.dumps(r) for r in rows)); return str(p)
    g = w("g", [{"id": f"q{i}", "split": "dev", "type": "lookup", "gold_chunks": ["x", "y"]} for i in range(4)])
    a = w("a", [{"id": f"q{i}", "parsed": {"parse_ok": True, "abstain": i == 0, "citations": [1]}} for i in range(4)])
    j = w("j", [{"id": "q1", "correct": "correct", "ok": True}, {"id": "q2", "correct": "wrong", "ok": True}, {"id": "q3", "correct": "partial", "ok": True}])
    t = w("t", [{"id": "q0", "top5": ["x", "y"], "gold": {"x": {"rerank": 1}, "y": {"rerank": 2}}}, {"id": "q1", "top5": ["x", "y"], "gold": {"x": {"rerank": 1}, "y": {"rerank": 2}}}, {"id": "q2", "top5": ["x"], "gold": {"x": {"rerank": 1}, "y": {"rerank": 8}}}, {"id": "q3", "top5": ["z"], "gold": {"x": {"rerank": 14}, "y": {"rerank": None, "fused": 30}}}])
    out = tmp_path / "o.csv"
    FA.main(["--golden", g, "--answers", a, "--judged", j, "--trace", t, "--out-csv", str(out)])
    text = capsys.readouterr().out
    assert "4 dev answerable" in text and "gold fully in context 1, partly 1, absent 0" in text
    assert "where the" in text and "all gold chunks inside the first k" in text
    assert out.exists() and out.with_suffix(".ids.csv").exists()


def test_where_lost_and_full_at_k():
    rows = [{"id": "a", "group": "answerable"}, {"id": "b", "group": "answerable"}]
    tr = {"a": {"gold": {"x": {"rerank": 8}, "y": {"rerank": 14}, "z": {"rerank": None, "fused": 30}, "w": {"rerank": 2}}},
          "b": {"gold": {"x": {"rerank": 1}, "y": {"rerank": None, "fused": None, "bm25": 150, "dense": None}, "z": {"rerank": None, "fused": None, "bm25": None, "dense": None}}}}
    c = FA.where_lost({}, rows, tr)
    assert list(c.values()) == [1, 1, 1, 1, 1]
    fk, n = FA.full_at_k(rows, tr)
    assert n == 2 and fk[5] == 0.0 and fk[20] == 0.0
    fk2, _ = FA.full_at_k([{"id": "c", "group": "answerable"}], {"c": {"gold": {"x": {"rerank": 3}, "y": {"rerank": 9}}}})
    assert fk2[5] == 0.0 and fk2[10] == 1.0


def test_pool_ceiling():
    rows = [{"id": "a", "group": "answerable"}, {"id": "b", "group": "answerable"}]
    tr = {"a": {"gold": {"x": {"bm25": 5, "dense": None}, "y": {"bm25": None, "dense": 40}}},
          "b": {"gold": {"x": {"bm25": 150, "dense": 10}}}}
    c, n = FA.pool_ceiling(rows, tr)
    assert n == 2 and c[20] == 0.5 and c[50] == 1.0 and c[200] == 1.0