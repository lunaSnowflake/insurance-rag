import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rag"))
sys.path.insert(0, str(ROOT / "src" / "eval"))
pytest.importorskip("numpy")
import trace_retrieval as T  # noqa: E402


def setup(tmp):
    chunks = [{"chunk_id": f"d:{i}", "doc_id": "d", "text": f"clause {i} waiting period cover room rent limit item{i}"} for i in range(30)]
    cp = tmp / "c.jsonl"; cp.write_text("\n".join(json.dumps(c) for c in chunks))
    qs = [{"id": f"q{i}", "split": "dev", "type": "lookup", "language": "en", "question": f"what is the waiting period item{i}", "gold_chunks": [f"d:{i}"]} for i in range(6)]
    gp = tmp / "g.jsonl"; gp.write_text("\n".join(json.dumps(q) for q in qs))
    return ["--chunks", str(cp), "--golden", str(gp), "--embedder", "hash", "--reranker", "hash", "--pool", "10", "--depth", "20"]


def ids(p):
    return [json.loads(l).get("id") for l in open(p) if l.strip() and "_meta" not in l]


def test_resume_finishes_the_rest_and_does_not_redo(tmp_path):
    base = setup(tmp_path); out = tmp_path / "t.jsonl"
    T.main(base + ["--out", str(out)])
    full = out.read_text()
    lines = full.splitlines()
    out.write_text("\n".join(lines[:4]) + "\n" + lines[4][:30])          # meta + 3 questions + a half-written line (a killed run)
    T.main(base + ["--out", str(out), "--resume"])
    assert ids(out) == [f"q{i}" for i in range(6)] and out.read_text() == full
    before = out.read_text()
    T.main(base + ["--out", str(out), "--resume"])                         # complete: nothing happens
    assert out.read_text() == before


def test_resume_refuses_other_settings_and_no_resume_overwrites(tmp_path):
    base = setup(tmp_path); out = tmp_path / "t.jsonl"
    T.main(base + ["--out", str(out)])
    other = [x if x != "10" else "12" for x in base]
    with pytest.raises(SystemExit, match="different settings"):
        T.main(other + ["--out", str(out), "--resume"])
    out.write_text(out.read_text().splitlines()[0] + "\n")
    T.main(base + ["--out", str(out)])                                      # without --resume the file is rebuilt from scratch
    assert len(ids(out)) == 6
    with pytest.raises(SystemExit, match="--pool 30 is larger"):
        T.main([x if x != "10" else "30" for x in base] + ["--out", str(out)])