import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
import rerank_bakeoff as RB


def fixture(tmp, n=6):
    chunks = [{"chunk_id": f"d:{i}", "doc_id": "d", "text": f"clause about item{i} waiting period"} for i in range(12)]
    cp = tmp / "c.jsonl"; cp.write_text("\n".join(json.dumps(c) for c in chunks))
    gold = [{"id": f"q{i}", "split": "dev", "type": "lookup", "question": f"waiting period item{i}", "gold_chunks": [f"d:{i}"]} for i in range(n)]
    gold.append({"id": "qp", "split": "dev", "type": "partial", "question": "x", "gold_chunks": ["d:1"]})
    gold.append({"id": "qt", "split": "dev", "type": "trap", "question": "x", "gold_chunks": []})
    gp = tmp / "g.jsonl"; gp.write_text("\n".join(json.dumps(g) for g in gold))
    tr = [{"_meta": {}}] + [{"id": f"q{i}", "pool": [f"d:{j}" for j in range(12) if j != i] + [f"d:{i}"]} for i in range(n)]
    tp = tmp / "t.jsonl"; tp.write_text("\n".join(json.dumps(t) for t in tr))
    return ["--trace", str(tp), "--chunks", str(cp), "--golden", str(gp)]


def test_metrics_and_paired():
    gold = {"a": {"x"}, "b": {"y", "z"}}
    m = RB.metrics({"a": ["q", "x"], "b": ["y", "z", "w"]}, gold)
    assert m["full@5"] == 1.0 and m["any@5"] == 1.0 and m["mrr"] == pytest.approx((0.5 + 1.0) / 2)
    assert RB.paired({"a": ["q"] * 10 + ["x"], "b": ["y", "z"]}, {"a": ["x"], "b": ["y", "q", "z"] + ["w"] * 9}, gold) == (1, 0)


def test_hash_run_improves_a_bad_pool_and_resumes(tmp_path, capsys):
    base = fixture(tmp_path); out = tmp_path / "o.jsonl"
    RB.main(base + ["--provider", "hash", "--model", "hash", "--out", str(out), "--limit", "3"])
    assert len(out.read_text().splitlines()) == 4
    RB.main(base + ["--provider", "hash", "--model", "hash", "--out", str(out)])
    text = capsys.readouterr().out
    assert "resume: 3 questions already done" in text and len(out.read_text().splitlines()) == 7
    assert "CANDIDATE" in text and "full@10 paired: gained" in text
    with pytest.raises(SystemExit, match="was made with"):
        RB.main(base + ["--provider", "hash", "--model", "other", "--out", str(out)])


def test_dry_run_and_guards(tmp_path, capsys, monkeypatch):
    base = fixture(tmp_path)
    RB.main(base + ["--dry-run"])
    assert "6 dev answerable questions" in capsys.readouterr().out            # partial and trap are left out
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="VOYAGE_API_KEY"):
        RB.main(base)
    with pytest.raises(SystemExit, match="refusing the test split"):
        RB.main(base + ["--split", "test"])


def test_voyage_parse(monkeypatch):
    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    sent = {}
    def fake(req, timeout=0):
        sent["body"] = json.loads(req.data); sent["auth"] = req.headers["Authorization"]
        return R(json.dumps({"data": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}], "usage": {"total_tokens": 77}}).encode())
    monkeypatch.setattr(RB.urllib.request, "urlopen", fake)
    sc, tk = RB.score_voyage("q", ["a", "b"], "rerank-2.5", "KEY12345")
    assert sc == [0.1, 0.9] and tk == 77 and sent["body"]["model"] == "rerank-2.5" and sent["auth"] == "Bearer KEY12345"


def test_cohere_parse_and_defaults(monkeypatch, tmp_path, capsys):
    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    sent = {}
    def fake(req, timeout=0):
        sent["body"] = json.loads(req.data); sent["url"] = req.full_url
        return R(json.dumps({"results": [{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.2}], "meta": {"billed_units": {"search_units": 1}}}).encode())
    monkeypatch.setattr(RB.urllib.request, "urlopen", fake)
    sc, u = RB.score_cohere("q", ["a", "b"], "rerank-v3.5", "K")
    assert sc == [0.2, 0.8] and u == 1 and sent["url"].endswith("/v2/rerank") and sent["body"]["top_n"] == 2
    base = fixture(tmp_path)
    RB.main(base + ["--provider", "cohere", "--dry-run"])
    assert "cohere: one call per question = 6 calls" in capsys.readouterr().out
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="COHERE_API_KEY"):
        RB.main(base + ["--provider", "cohere"])