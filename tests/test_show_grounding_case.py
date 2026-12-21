import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import show_grounding_case as S

CH = lambda i, t: {"chunk_id": i, "text": t, "plan": "Plan X", "insurer": "Acme"}  # noqa: E731
REC = {"id": "q1", "question": "waiting period?", "retrieved": [], "gold_chunks": ["a", "b"],
       "gold_context": [CH("a", "Cataract is covered after 24 months of continuous coverage."), CH("b", "Hernia: 12 months.")]}


def test_number_in_uncited_excerpt_is_a_citation_slip():
    d = {"shown": ["a", "b"], "parsed": {"answer": "Hernia has a 24 months wait [2].", "citations": [2]}}
    c = S.case(REC, d, "x")
    assert c["flag_cited"] and not c["flag_shown"]
    assert "citation slip" in S.verdict(c)


def test_number_in_no_excerpt_is_flagged_everywhere():
    d = {"shown": ["a", "b"], "parsed": {"answer": "Wait is 36 months [1].", "citations": [1]}}
    c = S.case(REC, d, "x")
    assert c["flag_shown"] and "NOT in any excerpt" in S.verdict(c)


def test_grounded_answer_has_no_flag():
    d = {"shown": ["a", "b"], "parsed": {"answer": "Cataract waits 24 months [1].", "citations": [1]}}
    assert "no flag" in S.verdict(S.case(REC, d, "x"))