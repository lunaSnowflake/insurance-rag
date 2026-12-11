import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import rewrite_queries as W
import retrieval_eval as R


def test_clean_one_line_and_loud_failures():
    assert W.clean('  "How many days of grace for monthly premium?"  \nextra') == "How many days of grace for monthly premium?"
    assert W.clean("Rewritten question: Is X covered?") == "Is X covered?"
    for bad in ("", "   \n", None, "x" * 700):
        with pytest.raises(ValueError):
            W.clean(bad)


def test_parse_provider_shapes():
    assert W.parse_gemini({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}) == "hi"
    with pytest.raises(ValueError, match="blocked: SAFETY"):
        W.parse_gemini({"promptFeedback": {"blockReason": "SAFETY"}})
    assert W.parse_anthropic({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}) == "ab"
    with pytest.raises(ValueError):
        W.parse_anthropic({"error": "x"})


def test_prompt_contains_question_only_and_is_versioned():
    p = W.build_prompt("  mera claim kab milega?  ")
    assert p.rstrip().endswith("Rewritten question:") and "mera claim kab milega?" in p
    assert len(W.PROMPT_ID) == 8 and W.PROMPT_ID == W.PROMPT_ID.lower()
    for word in ("gold", "chunk", "answer:", "split"):
        assert word not in W.PROMPT.lower().replace("do not answer", "")


class _Resp:
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self): return json.dumps(self.body).encode()


def test_post_json_retries_rate_limit_then_succeeds():
    calls, sleeps = [], []

    def opener(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {}, __import__("io").BytesIO(b"rate"))
        return _Resp({"ok": 1})

    assert W.post_json("http://x", {}, {}, sleep=sleeps.append, opener=opener) == {"ok": 1}
    assert len(calls) == 3 and sleeps == [3, 6]


def test_post_json_does_not_retry_client_errors():
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, __import__("io").BytesIO(b"nope"))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        W.post_json("http://x", {}, {}, sleep=lambda s: None, opener=opener)


def _golden(tmp_path):
    rows = [dict(id="q1", split="dev", question="alpha beta?", gold_chunks=["d:1"], verified_by_human=True),
            dict(id="q2", split="dev", question="gamma delta?", gold_chunks=["d:2"], verified_by_human=True),
            dict(id="q3", split="test", question="epsilon?", gold_chunks=["d:3"], verified_by_human=True)]
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def test_script_resumes_refuses_test_and_refuses_model_change(tmp_path):
    g, out = _golden(tmp_path), tmp_path / "rw.jsonl"
    with pytest.raises(SystemExit, match="test split"):
        W.main(["--golden", str(g), "--split", "test", "--provider", "echo", "--out", str(out)], sleep=lambda s: None)
    W.main(["--golden", str(g), "--provider", "echo", "--out", str(out), "--limit", "1", "--pause", "0"], sleep=lambda s: None)
    meta, d = W.load_rewrites(out)
    assert meta["prompt_id"] == W.PROMPT_ID and list(d) == ["alpha beta?"] and d["alpha beta?"][0] == "alpha beta?"
    W.main(["--golden", str(g), "--provider", "echo", "--out", str(out), "--pause", "0"], sleep=lambda s: None)
    assert set(W.load_rewrites(out)[1]) == {"alpha beta?", "gamma delta?"}
    lines = [l for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 3                                   # meta + 2, nothing written twice
    with pytest.raises(SystemExit, match="refusing to mix"):
        W.main(["--golden", str(g), "--provider", "echo", "--model", "other", "--out", str(out)], sleep=lambda s: None)


def test_model_is_required_for_real_providers(tmp_path):
    with pytest.raises(SystemExit, match="--model is required"):
        W.main(["--golden", str(_golden(tmp_path)), "--provider", "gemini", "--out", str(tmp_path / "o.jsonl")])


def _units():
    return R.clause_units([dict(chunk_id=f"d:{i}", doc_id="d", text=t) for i, t in
                           enumerate(["free look period thirty days", "grace period premium monthly", "waiting period illness"])])


def test_rewrite_retriever_modes_and_missing():
    bm = R.BM25Retriever(_units())
    mapping = {"der se bhara paisa?": ("grace period premium", 120.0)}
    q = "der se bhara paisa?"
    R._REPLAY["ms"] = 0.0
    assert R.RewriteRetriever(bm, mapping, "replace").rank(q, 1)[0]["id"] == "d:1"
    assert R._REPLAY["ms"] == 120.0                          # rewrite latency is counted
    assert R.RewriteRetriever(bm, mapping, "append").rank(q, 1)[0]["id"] == "d:1"
    assert R._rewritten(q, "x y", "append") == q + " x y" and R._rewritten(q, "x y", "replace") == "x y"
    with pytest.raises(RuntimeError, match="no rewrite"):
        R.RewriteRetriever(bm, mapping, "replace").rank("other", 1)


def test_harness_adds_rewrite_rows_end_to_end(tmp_path, capsys):
    chunks = tmp_path / "c.jsonl"
    chunks.write_text("\n".join(json.dumps(dict(chunk_id=f"d:{i}", doc_id="d", text=t)) for i, t in
                                enumerate(["free look period thirty days", "grace period premium monthly",
                                           "waiting period illness"])))
    gold = tmp_path / "g.jsonl"
    gold.write_text(json.dumps(dict(id="q1", split="dev", question="der se bhara paisa?", language="hinglish",
                                    type="lookup", gold_chunks=["d:1"], verified_by_human=True, author="x")))
    rw = tmp_path / "rw.jsonl"
    rw.write_text(json.dumps({"_meta": {"provider": "echo", "model": "m", "prompt_id": "p"}}) + "\n"
                  + json.dumps({"question": "der se bhara paisa?", "rewrite": "grace period premium", "ms": 5}) + "\n")
    pq = tmp_path / "pq.jsonl"
    R.main(["--chunks", str(chunks), "--golden", str(gold), "--split", "dev", "--retrievers", "bm25", "dense", "hybrid",
            "--rerank", "2", "--embedder", "hash", "--reranker", "hash", "--sets", "clause", "--rewrites", str(rw),
            "--rewrite-mode", "replace", "append", "--per-question", str(pq)])
    rows = {json.loads(l)["row"]: json.loads(l) for l in pq.read_text().splitlines()}
    assert "clause+bm25" in rows and "clause+bm25+rw" in rows and "clause+hybrid+rerank2+rw+orig" in rows
    assert not any("scope" in r and "+rw" in r for r in rows)
    assert rows["clause+bm25"]["hit@1"] == 0.0 and rows["clause+bm25+rw"]["hit@1"] == 1.0   # the rewrite fixes this one


def test_harness_refuses_missing_rewrites(tmp_path):
    chunks = tmp_path / "c.jsonl"
    chunks.write_text(json.dumps(dict(chunk_id="d:1", doc_id="d", text="a b c")))
    gold = tmp_path / "g.jsonl"
    gold.write_text(json.dumps(dict(id="q1", split="dev", question="a?", language="en", type="lookup",
                                    gold_chunks=["d:1"], verified_by_human=True, author="x")))
    rw = tmp_path / "rw.jsonl"
    rw.write_text(json.dumps({"_meta": {}}) + "\n")
    with pytest.raises(SystemExit, match="no rewrite for 1 questions"):
        R.main(["--chunks", str(chunks), "--golden", str(gold), "--retrievers", "bm25", "--sets", "clause", "--rewrites", str(rw)])


def test_retry_after_header_is_honoured_and_capped():
    import io
    sleeps = []

    def make(code, hdr):
        def opener(req, timeout):
            if not sleeps:
                raise urllib.error.HTTPError(req.full_url, code, "x", hdr, io.BytesIO(b"busy"))
            return _Resp({"ok": 1})
        return opener

    assert W.post_json("http://x", {}, {}, sleep=sleeps.append, opener=make(429, {"Retry-After": "7"})) == {"ok": 1}
    assert sleeps == [7.0]
    sleeps.clear()
    W.post_json("http://x", {}, {}, sleep=sleeps.append, opener=make(503, {"Retry-After": "9999"}))
    assert sleeps == [120.0]
    sleeps.clear()
    W.post_json("http://x", {}, {}, sleep=sleeps.append, opener=make(429, {"Retry-After": "soon"}))
    assert sleeps == [3]                                   # unreadable header -> normal backoff


def test_script_stops_with_resume_hint_when_provider_keeps_failing(tmp_path, monkeypatch):
    g, out = _golden(tmp_path), tmp_path / "rw.jsonl"
    calls = []

    def flaky(model, key, prompt, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("HTTP 429 from provider: quota")
        return "ok rewrite"

    monkeypatch.setitem(W.PROVIDERS, "echo", (flaky, None))
    with pytest.raises(SystemExit, match="run the same command again to resume"):
        W.main(["--golden", str(g), "--provider", "echo", "--out", str(out), "--pause", "0"], sleep=lambda s: None)
    assert list(W.load_rewrites(out)[1]) == ["alpha beta?"]          # the first rewrite was kept
    W.main(["--golden", str(g), "--provider", "echo", "--out", str(out), "--pause", "0"], sleep=lambda s: None)
    assert set(W.load_rewrites(out)[1]) == {"alpha beta?", "gamma delta?"}


def test_progress_is_a_noop_without_tqdm_and_wired_with_it(monkeypatch):
    import types
    import _progress as P
    monkeypatch.setitem(sys.modules, "tqdm", None)                  # makes `from tqdm import tqdm` raise ImportError
    data = [1, 2, 3]
    assert P.progress(data, desc="x") is data
    seen = {}

    class FakeBar(list):
        def __init__(self, it, **kw):
            super().__init__(it)
            seen.update(kw)
    fake = types.ModuleType("tqdm")
    fake.tqdm = FakeBar
    monkeypatch.setitem(sys.modules, "tqdm", fake)
    out = R.evaluate(R.BM25Retriever(_units()), [dict(id="q", type="t", language="en", gold_chunks=["d:1"],
                                                       question="grace period premium")], desc="my row")
    assert len(out) == 1 and seen["desc"] == "my row" and seen["total"] == 1 and seen["disable"] is None and seen["leave"] is False