import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import retrieval_eval as R


def rows():
    return [dict(chunk_id=f"d:{i}", doc_id="d", text=("alpha%d " % i) * 40) for i in range(6)]


def test_fixed_windows_cover_gold_and_overlap():
    u = R.fixed_units(rows(), size=100, overlap=0.1)
    assert len(u) > 1
    covered = set().union(*(x["spans"].keys() for x in u))
    assert covered == {f"d:{i}" for i in range(6)}


def test_bm25_ranks_matching_chunk_first():
    units = R.clause_units(rows())
    top = R.BM25Retriever(units).rank("alpha3", 3)[0]
    assert top["id"] == "d:3"


def test_score_question_multi_gold():
    ranked = [dict(spans={"a": 1.0}), dict(spans={"b": 1.0})]
    hit, rec, rr = R.score_question(ranked, ["b", "a"])
    assert hit[1] == 1.0 and rec[1] == 0.5 and rec[3] == 1.0 and rr == 1.0


def _two_docs():
    nb = [dict(id="nb:a", doc="nb-doc", text="niva bupa app vouchers niva bupa app", etext="x", spans={}),
          dict(id="nb:b", doc="nb-doc", text="free look period thirty days return policy", etext="x", spans={})]
    ic = [dict(id="ic:a", doc="icici-doc", text="free look period thirty days icici lombard", etext="x", spans={}),
          dict(id="ic:b", doc="icici-doc", text="grace period premium instalment", etext="x", spans={})]
    return nb + ic


def test_detect_and_strip_brand():
    docs = ["nb-reassure30-pw", "icici-chi-pw"]
    assert R.detect_docs("Niva Bupa me free look kitna hai?", docs) == ["nb-reassure30-pw"]
    assert R.detect_docs("ICICI Lombard ambulance", docs) == ["icici-chi-pw"]
    assert R.detect_docs("compare Niva Bupa and ICICI", docs) == docs
    assert R.detect_docs("how long is the free look period", docs) == []
    assert R.strip_brand("Niva Bupa free look?", "nb-reassure30-pw") == "free look?"


def test_scoped_retriever_filters_document_and_drops_brand():
    units = _two_docs()
    base = R.BM25Retriever(units)
    q = "Niva Bupa return policy free look"
    assert len(base.rank(q, 4)) == 4
    sc = R.ScopedRetriever(base)
    assert sc.rank("niva bupa return policy free look", 1)[0]["id"] == "nb:b"
    assert all(u["doc"] == "nb-doc" for u in sc.rank("niva bupa free look", 5))
    assert len(sc.rank("free look", 4)) == 4               # no insurer named -> unscoped


def test_scoped_dense_uses_matrix_slice():
    units = _two_docs()
    de = R.DenseRetriever(units, R.HashEmbedder(), "text")
    sc = R.ScopedRetriever(de)
    assert all(u["doc"] == "icici-doc" for u in sc.rank("icici lombard grace period", 5))


def test_rerank_reorders_pool_but_keeps_only_pool_members():
    units = _two_docs()
    bm = R.BM25Retriever(units)
    rr = R.RerankRetriever(bm, R.HashCrossEncoder(), pool=3)
    out = rr.rank("grace period premium instalment", 2)
    assert out[0]["id"] == "ic:b" and len(out) == 2
    pool_ids = {u["id"] for u in bm.rank("grace period premium instalment", 3)}
    assert {u["id"] for u in out} <= pool_ids


def test_rerank_inside_scope_is_restricted():
    units = _two_docs()
    hy = R.HybridRetriever(units, [R.BM25Retriever(units), R.DenseRetriever(units, R.HashEmbedder(), "text")])
    sc = R.ScopedRetriever(R.RerankRetriever(hy, R.HashCrossEncoder(), pool=4))
    assert all(u["doc"] == "nb-doc" for u in sc.rank("niva bupa free look", 3))


def test_dense_rejects_non_finite_query_vector():
    import numpy as np
    import pytest

    class Bad(R.HashEmbedder):
        def encode(self, texts, batch_size=16, cache=True):
            v = super().encode(texts)
            if not cache:
                v[:] = np.nan
            return v

    de = R.DenseRetriever(_two_docs(), Bad(), "text")
    with pytest.raises(RuntimeError, match="NaN"):
        de.rank("free look", 2)


def test_full_recall_counts_only_questions_with_every_gold_chunk(tmp_path):
    ranked = [dict(id="a", spans={"g1": 1.0}), dict(id="b", spans={"g2": 1.0})]
    hit, rec, rr = R.score_question(ranked, ["g1", "g2", "g3"])
    assert hit[1] == 1.0 and rec[10] < 1.0
    per = [dict(type="t", language="en", author="a", ngold="2+", hit=hit, rec=rec, rr=rr, cost=1, ms=1)]
    d = R.summarise(per, "x")[0][2]
    assert d["full@5"] == 0.0 and d["recall@5"] > 0


def test_pool_ceiling_any_vs_all_gold():
    units = _two_docs()
    for u in units:
        u["spans"] = {u["id"]: 1.0}
    bm = R.BM25Retriever(units)
    qs = [dict(question="free look period thirty days", gold_chunks=["nb:b", "ic:a"]),
          dict(question="grace period premium instalment", gold_chunks=["ic:b"]),
          dict(question="anything", gold_chunks=[])]
    any2, full2 = R.pool_ceiling(bm, qs, 2)
    any4, full4 = R.pool_ceiling(bm, qs, 4)
    assert full4 == 1.0 and any4 == 1.0          # pool of everything finds everything
    assert full2 <= any2 <= 1.0


def test_query_cache_replays_vector_and_time_then_refuses_after_unload():
    emb = R.HashEmbedder()
    emb.precompute(["free look period"])
    v1, ms1 = emb.qcache["free look period"]
    R._REPLAY["ms"] = 0.0
    v2 = emb.encode_query("free look period")
    assert (v1 == v2).all() and R._REPLAY["ms"] == ms1          # stored time is added to the row's latency
    emb.unload()
    assert emb.encode_query("free look period") is not None     # still served from memory
    import pytest
    with pytest.raises(RuntimeError, match="not embedded"):
        emb.encode_query("a question that was never embedded")


def test_reranker_halves_batch_then_falls_back_to_cpu_on_oom():
    calls = []

    class Fake:
        def __init__(self, ok_batch):
            self.ok_batch = ok_batch

        def predict(self, pairs, batch_size=4, show_progress_bar=False):
            calls.append(batch_size)
            if batch_size > self.ok_batch:
                raise RuntimeError("MPS backend out of memory (MPS allocated: 7 GiB)")
            return [0.5] * len(pairs)

    ce = R.CrossEncoder(device="mps", batch_size=4)
    ce.model = Fake(ok_batch=1)
    assert ce.predict([("q", "t")] * 3) == [0.5, 0.5, 0.5]
    assert calls == [4, 2, 1] and ce.batch_size == 1            # 4 -> 2 -> 1, then succeeds

    ce2 = R.CrossEncoder(device="mps", batch_size=1)
    ce2.model = Fake(ok_batch=0)                                # fails even at batch 1
    loaded = []
    ce2._load = lambda: (loaded.append(ce2.device), setattr(ce2, "model", Fake(ok_batch=99)))
    assert ce2.predict([("q", "t")]) == [0.5] and ce2.fell_back and loaded == ["cpu"]


def test_reranker_does_not_swallow_other_errors():
    import pytest

    class Boom:
        def predict(self, *a, **k):
            raise RuntimeError("something else")

    ce = R.CrossEncoder()
    ce.model = Boom()
    with pytest.raises(RuntimeError, match="something else"):
        ce.predict([("q", "t")])