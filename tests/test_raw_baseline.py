import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import retrieval_eval as R

CLAUSES = [
    ("d:1", "2.1 Grace period means thirty days for annual premium and fifteen days for monthly premium payment."),
    ("d:2", "3.4 Waiting period for pre existing diseases is thirty six months of continuous coverage under the policy."),
    ("d:3", "5.9 Hospital must have ten inpatient beds in towns with population below ten lakh people."),
]


def chunk_rows():
    return [dict(chunk_id=i, doc_id="d", text=t, embed_text=t) for i, t in CLAUSES]


# raw text differs from the clause text: page header/footer noise, line breaks mid-sentence, an extra paragraph
RAW = ("ACME HEALTH POLICY WORDING page 1\n\n2.1 Grace period means thirty days for annual premium\nand fifteen days for monthly "
       "premium payment.\n\nACME HEALTH page 2\n\n3.4 Waiting period for pre existing diseases is thirty six months of\ncontinuous "
       "coverage under the policy.\n\nPage 3 of 9\n\n5.9 Hospital must have ten inpatient beds in towns with population below ten lakh people.")


def test_raw_windows_cover_clauses_despite_noise_and_report_quality():
    units, rep = R.raw_units(chunk_rows(), {"d": RAW}, size=30, overlap=0.1)
    assert len(units) >= 3 and all(u["id"].startswith("d:raw#") for u in units)
    covered = set().union(*[set(u["spans"]) for u in units])
    assert covered == {"d:1", "d:2", "d:3"}
    n, cov, share = rep["d"]
    assert (n, cov) == (3, 3) and share > 0.9


def test_chunk_missing_from_raw_text_is_reported_as_uncovered():
    rows = chunk_rows() + [dict(chunk_id="d:9", doc_id="d", text="9.9 A clause that the extraction lost completely and never shows up",
                                embed_text="x")]
    _, rep = R.raw_units(rows, {"d": RAW}, size=30)
    n, cov, share = rep["d"]
    assert n == 4 and cov == 3 and share < 0.9


def test_raw_units_plug_into_the_normal_scoring():
    units, _ = R.raw_units(chunk_rows(), {"d": RAW}, size=30, overlap=0.1)
    r = R.BM25Retriever(units)
    per = R.evaluate(r, [dict(id="q", type="lookup", language="en", author="x", gold_chunks=["d:3"],
                              question="hospital inpatient beds town population")])
    assert per[0]["hit"][1] == 1.0 and per[0]["rr"] == 1.0


def _pdf(text):
    """A one-page PDF written by hand (no library needed to make it)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
    objs[3] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF".encode()
    return out


def test_extract_pdf_text_reads_a_real_pdf(tmp_path):
    pytest.importorskip("pypdf")
    p = tmp_path / "x.pdf"
    p.write_bytes(_pdf("grace period fifteen days"))
    backend, text = R.extract_pdf_text(p)
    assert backend == "pypdf" and "grace period fifteen days" in text


def test_harness_runs_the_raw_set_end_to_end(tmp_path, capsys, monkeypatch):
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "d.pdf").write_bytes(b"not read: extraction is stubbed")
    monkeypatch.setattr(R, "extract_pdf_text", lambda path: ("stub", RAW))
    src = tmp_path / "sources.csv"
    src.write_text("doc_id,local_path\nd,d.pdf\n")
    chunks = tmp_path / "c.jsonl"
    chunks.write_text("\n".join(json.dumps(r) for r in chunk_rows()))
    golden = tmp_path / "g.jsonl"
    golden.write_text(json.dumps(dict(id="q1", split="dev", question="hospital inpatient beds town population", language="en",
                                      type="lookup", author="x", insurer="x", gold_chunks=["d:3"], verified_by_human=True)))
    (tmp_path / "pdfs").joinpath("d.pdf").write_bytes(b"")
    R.main(["--chunks", str(chunks), "--golden", str(golden), "--sets", "raw", "--size", "30", "--retrievers", "bm25",
            "--embedder", "hash", "--pdf-root", str(tmp_path / "pdfs"), "--sources", str(src),
            "--out", str(tmp_path / "o.csv")])
    text = capsys.readouterr().out
    assert "raw PDF text via stub" in text and "d: 3/3 clause chunks are covered" in text
    row = [r for r in csv.DictReader(open(tmp_path / "o.csv")) if r["slice"] == "all"][0]
    assert row["row"] == "raw30+bm25" and float(row["hit@1"]) == 1.0


def test_missing_pdf_is_a_clear_error(tmp_path):
    src = tmp_path / "sources.csv"
    src.write_text("doc_id,local_path\nd,nope.pdf\n")
    chunks, golden = tmp_path / "c.jsonl", tmp_path / "g.jsonl"
    chunks.write_text("\n".join(json.dumps(r) for r in chunk_rows()))
    golden.write_text(json.dumps(dict(id="q1", split="dev", question="x", language="en", type="t", author="a", insurer="x",
                                      gold_chunks=["d:1"], verified_by_human=True)))
    with pytest.raises(SystemExit, match="no PDF for doc_id 'd'"):
        R.main(["--chunks", str(chunks), "--golden", str(golden), "--sets", "raw", "--embedder", "hash",
                "--pdf-root", str(tmp_path), "--sources", str(src)])