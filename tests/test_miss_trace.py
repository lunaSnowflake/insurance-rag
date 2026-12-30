import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import miss_report as M
import retrieval_eval as R
import trace_retrieval as T

TEXTS = {
    "d:1": "cataract surgery waiting period twenty four months", "d:2": "hernia waiting period twelve months",
    "d:3": "room rent limit one percent of sum insured", "d:4": "ambulance charges covered up to two thousand rupees",
    "d:5": "grace period for renewal is thirty days", "d:6": "maternity cover waiting period nine months",
    "d:7": "dialysis covered as day care procedure", "d:7#1": "dialysis frequency limits and sub limits apply per year",
    "d:8": "free look period fifteen days after policy issue"}


def pipeline():
    rows = [{"chunk_id": k, "doc_id": "d", "text": v, "embed_text": v} for k, v in TEXTS.items()]
    units = R.clause_units(rows)
    emb, ce = R.HashEmbedder(), R.HashCrossEncoder()
    bm, de = R.BM25Retriever(units), R.DenseRetriever(units, emb, "etext")
    hy = R.HybridRetriever(units, [bm, de])
    return rows, units, bm, de, hy, ce


def test_trace_top5_equals_the_real_pipeline_and_ranks_are_consistent():
    rows, units, bm, de, hy, ce = pipeline()
    real = R.RerankRetriever(hy, ce, 20, "etext")
    for q, gold in (("cataract waiting period", ["d:1"]), ("renewal grace period days", ["d:5"]), ("something unrelated entirely", [])):
        t = T.trace_one(q, gold, bm, de, hy, ce, pool=20, top=5)
        assert t["top5"] == [u["id"] for u in real.rank(q, 5)]
        assert len(t["pool"]) == len(t["pool_scores"]) and t["pool_scores"] == sorted(t["pool_scores"], reverse=True)
        for g in gold:
            s = t["gold"][g]
            assert s["fused"] is not None and s["rerank"] is not None          # tiny corpus: everything is in the pool
            assert (s["rerank"] <= 5) == (g in t["top5"])


def test_gold_outside_the_pool_has_no_rerank_rank():
    rows, units, bm, de, hy, ce = pipeline()
    t = T.trace_one("cataract waiting period", ["d:3", "d:1"], bm, de, hy, ce, pool=2, top=1)
    assert t["gold"]["d:1"]["rerank"] == 1 and t["top5"] == ["d:1"]
    assert t["gold"]["d:3"]["rerank"] is None and t["gold"]["d:3"]["fused"] is not None


def test_chunk_id_helpers():
    assert M.base_id("d:7#1") == "d:7" and M.parent_id("d:6.2.1") == "d:6.2" and M.parent_id("d:f.ii/title") == "d:f.ii"
    assert M.parent_id("d:7#1") is None and M.parent_id("d:table-p8-1") is None and M.doc_of("nb:6.2") == "nb"


def test_stage_names_the_first_stage_that_lost_the_chunk():
    base = {"id": "g", "bm25": 3, "dense": None, "fused": 30, "rerank": None}
    assert M.stage({**base, "rerank": 2}, {"g"}) == 0
    assert M.stage({**base, "rerank": 9}, set()) == 1
    assert M.stage(base, set()) == 2
    assert M.stage({**base, "fused": None}, set()) == 3
    assert M.stage({**base, "fused": None, "bm25": None}, set()) == 4


def test_expansion_recovers_split_parts_and_siblings_but_not_other_documents(tmp_path):
    rows = [{"chunk_id": c, "text": "w " * 10} for c in ("d:7", "d:7#1", "d:6.2.1", "d:6.2.2", "d:6.2.3", "d:9", "e:7")]
    by_id, ch = M.index_chunks(rows)
    assert M.expand(["d:7"], by_id, ch, None, 6) == {"d:7"}
    assert M.expand(["d:7"], by_id, ch, "e1", 6) == {"d:7", "d:7#1"}
    assert M.expand(["d:6.2.1"], by_id, ch, "e1", 6) == {"d:6.2.1"}
    assert M.expand(["d:6.2.1"], by_id, ch, "e2", 6) == {"d:6.2.1", "d:6.2.2", "d:6.2.3"}
    assert M.expand(["d:6.2.1"], by_id, ch, "e2", 2) == {"d:6.2.1"}               # parent has 3 children > cap
    golden = {"q1": {"id": "q1", "type": "lookup", "language": "en", "question": "x", "gold_chunks": ["d:7", "d:7#1"]},
              "q2": {"id": "q2", "type": "no_answer", "language": "en", "question": "y", "gold_chunks": []}}
    gst = lambda r: {"bm25": r, "dense": r, "fused": r, "rerank": r}  # noqa: E731
    trace = {"q1": {"gold": {"d:7": {**gst(1)}, "d:7#1": {"bm25": 40, "dense": None, "fused": None, "rerank": None}}, "pool": ["d:7"],
                    "pool_scores": [0.9], "top5": ["d:7", "d:9"], "q_tokens": 12},
             "q2": {"gold": {}, "pool": ["d:9"], "pool_scores": [0.1], "top5": ["d:9"], "q_tokens": 5}}
    rs = M.analyse(trace, by_id, ch, golden)
    assert len(rs) == 1                                                          # the trap question has no gold: not analysed
    r = rs[0]
    assert not r["full"] and r["any"] and r["n_have"] == 1 and r["stages"] == {"d:7": 0, "d:7#1": 3}
    assert r["cov"][None] == 1 and r["cov"]["e1"] == 2                           # E1 brings the missing split part
    assert r["any_split"] and r["top1_kind"] == "gold" and r["extra_words"]["e1"] == 10
    lines = []
    M.report(rs, trace, golden, None, out=lines.append)
    text = "\n".join(lines)
    assert "5b. HOW MUCH WOULD MORE CHUNKS HELP" in text and "top 10" in text and "fused top 50" in text
    assert "1. FUNNEL" in text and "7. SIGNAL" in text and "trap questions" in text and "full 1/1 = 1.00" in text


def test_report_and_csv_cli(tmp_path, capsys):
    rows = [{"chunk_id": c, "text": "w " * 5, "doc_id": "d"} for c in ("d:1", "d:2", "d:2#1")]
    ch = tmp_path / "c.jsonl"
    ch.write_text("\n".join(json.dumps(r) for r in rows))
    g = tmp_path / "g.jsonl"
    g.write_text("\n".join(json.dumps(x) for x in (
        {"id": "q1", "type": "lookup", "language": "en", "question": "?", "gold_chunks": ["d:2", "d:2#1"]},
        {"id": "q2", "type": "lookup", "language": "en", "question": "??", "gold_chunks": ["d:1"]})))
    tr = tmp_path / "t.jsonl"
    st = {"bm25": 1, "dense": 1, "fused": 1, "rerank": 1}
    tr.write_text("\n".join(json.dumps(x) for x in (
        {"_meta": {}},
        {"id": "q1", "gold": {"d:2": st, "d:2#1": {"bm25": None, "dense": None, "fused": None, "rerank": None}}, "pool": ["d:2"], "pool_scores": [0.5],
         "top5": ["d:2"], "q_tokens": 3},
        {"id": "q2", "gold": {"d:1": st}, "pool": ["d:1"], "pool_scores": [0.7], "top5": ["d:1"], "q_tokens": 3})))
    out = tmp_path / "m.csv"
    M.main(["--trace", str(tr), "--chunks", str(ch), "--golden", str(g), "--out-csv", str(out)])
    text = capsys.readouterr().out
    assert "questions with gold chunks: 2" in text and "never surfaced" in text and "E1 + split-clause parts" in text
    csv_text = out.read_text()
    assert "q1" in csv_text and "q2" not in csv_text and "True" in csv_text           # q1 is recovered by E1, q2 is fully covered