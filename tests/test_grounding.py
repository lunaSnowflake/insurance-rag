import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import check_grounding as C
import grounding as G


def bad(answer, excerpts, question="", ignore=()):
    return G.ungrounded(answer, excerpts if isinstance(excerpts, list) else [excerpts], question, ignore)


@pytest.mark.parametrize("answer,excerpt", [
    ("Grace period is 15 days [1]", "fifteen days for monthly premium"),
    ("Waiting is 36 months", "thirty-six months of continuous coverage"),
    ("Waiting is thirty six months", "36 months of continuous coverage"),
    ("PED waiting is 3 years", "thirty six months of continuous coverage"),          # years <-> months
    ("It is 36 months", "a waiting period of 3 years"),
    ("towns under 10 lakh population", "population of less than 10,00,000"),
    ("population 10,00,000", "population of less than 10 lakh"),
    ("interest is 2% above the bank rate", "interest at two percent above the bank rate"),
    ("limit is Rs. 10,000", "maximum up to Rs.10,000 in case of road ambulance"),     # "Rs.10,000" is a number
    ("limit is Rs 7.5", "limit of 7.50"),
    ("a 8.0 D threshold", "more than 8 dioptres"),
    ("in the 3rd Policy Year", "at the end of the third Policy Year"),
    ("in the third Policy Year", "at the end of the 3rd Policy Year"),
    ("see clause 6.2.8", "6.2.8 Zonal pricing"),
    ("noted [1] and [2, 3]", "no figures here"),                                        # citation markers are not figures
    ("ReAssure 3.0 pays 30 days", "free look thirty days"),                             # needs the ignore list, below
])
def test_same_number_written_differently_is_grounded(answer, excerpt):
    assert bad(answer, excerpt, ignore=["ReAssure 3.0"]) == []


@pytest.mark.parametrize("answer,excerpt,expected", [
    ("Grace period is 22 days", "fifteen days", ["22"]),
    ("Waiting is 24 months", "36 months of continuous coverage", ["24 months"]),
    ("PED waiting is 5 years", "thirty six months", ["5 years"]),
    ("clause 6.2.9 applies", "6.2.8 Zonal pricing", ["6.2.9"]),
    ("it is 2 hours", "admitted for 24 hours", ["2"]),                  # 2 is not part of 24
    ("pays 10 lakh", "pays 1 lakh", ["10 lakh"]),
])
def test_a_number_missing_from_the_text_is_flagged(answer, excerpt, expected):
    assert bad(answer, excerpt) == expected


def test_clause_numbers_are_single_tokens_and_codes_are_ignored():
    assert bad("see 6.2.8", "clause 6 and clause 2 and clause 8") == ["6.2.8"]
    assert bad("UIN NBHHLIP27059V022627 and V2 apply", "nothing numeric") == []


def test_question_numbers_may_be_repeated_and_one_first_are_not_figures():
    assert bad("For your 5 hrs wait, they pay", "no numbers", "waited 5 hrs") == []
    assert bad("one of the hospitals, first of all", "no numbers") == []
    assert bad("only 2 beds", "ten beds") == ["2"]


def test_known_limit_it_checks_existence_not_pairing():
    # "Noida Zone 6" passes when a Zone 6 exists elsewhere in the text: documented in the module docstring
    assert bad("Noida is in Zone 6", "(b) Zone 2: Noida, Meerut (f) Zone 6: Rest of Andhra Pradesh") == []
    assert bad("Noida is in Zone 7", "(b) Zone 2: Noida, Meerut (f) Zone 6: Rest of Andhra Pradesh") == ["7"]


def test_cli_reports_flags_and_crosstabs_with_the_judge(tmp_path, capsys):
    ch = lambda i, t: dict(chunk_id=f"d:{i}", doc_id="d", insurer="Acme", plan="Care 3.0", clause_number=str(i),
                           clause_title="t", page_start=1, page_end=1, text=t)
    recs = [dict(id=f"q{i}", question="q?", type="lookup", language="en", insurer="x", gold_chunks=[f"d:{i}"],
                 retrieved=[ch(i, "grace period is fifteen days")], gold_context=[ch(i, "grace period is fifteen days")]) for i in (1, 2, 3)]
    ctx, ans, gold, jd = (tmp_path / n for n in ("c.jsonl", "a.jsonl", "g.jsonl", "j.jsonl"))
    ctx.write_text(json.dumps({"_meta": {"split": "dev"}}) + "\n" + "\n".join(json.dumps(r) for r in recs))
    text = {"q1": "Care 3.0 gives 15 days [1]", "q2": "Care 3.0 gives 22 days [1]", "q3": "Care 3.0 gives 15 days and a bonus [1]"}
    ans.write_text(json.dumps({"_meta": {"model": "m"}}) + "\n" + "\n".join(json.dumps(
        {"id": i, "raw": "", "shown": [f"d:{i[1]}"], "ms": 1, "parsed": dict(abstain=False, answer=t, citations=[1], bad_citations=[],
                                                                                 parse_ok=True)}) for i, t in text.items()))
    gold.write_text("\n".join(json.dumps(dict(id=f"q{i}", reference_answer="15 days")) for i in (1, 2, 3)))
    jd.write_text(json.dumps({"_meta": {}}) + "\n" + "\n".join(json.dumps(
        {"id": i, "ok": True, "correct": "correct", "faithful": f, "reason": "", "raw": ""}) for i, f in
        (("q1", True), ("q2", False), ("q3", False))))
    C.main(["--answers", str(ans), "--contexts", str(ctx), "--golden", str(gold), "--judge", str(jd)])
    out = capsys.readouterr().out
    assert "1 of 3 answers state a number" in out and "q2: ['22']" in out
    assert "flagged by both            1  ['q2']" in out and "flagged by the judge only  1  ['q3']" in out


def test_citation_marker_with_clause_letter_is_not_a_number():
    # q253: "[1, 7(a)]" means excerpt 7, clause (a); the 7 is not a figure the answer states
    ex = ["Surgical treatment waits 24 months of continuous coverage."]
    assert G.ungrounded("The wait is 24 months of continuous coverage [1, 7(a)].", ex, "q") == []
    assert G.ungrounded("The wait is 24 months [7(a)].", ex, "q") == []
    assert G.ungrounded("The wait is 7 months [1].", ex, "q") != []


def test_things_that_look_like_numbers_but_are_not_figures():
    ex = ["Free look period of 30 days."]
    ok = ["Free look is 30 days [1].",
          "Steps:\n1. Contact the insurer.\n2. Write to the officer.\n3. Approach the ombudsman. The free look is 30 days.",
          "COVID-19 is not mentioned; free look is 30 days.",
          "Under clause d.17.vi (page 22) the free look is 30 days.",
          "The excerpts cover only those two plans, and the free look is 30 days."]
    for a in ok:
        assert G.ungrounded(a, ex, "q") == [], a
    # real figures are still caught
    assert G.ungrounded("Rs.10,000 is payable.", ex, "q") != []
    assert G.ungrounded("Free look is 15 days.", ex, "q") != []
    assert G.ungrounded("It covers 2 plans and two years of waiting.", ex, "q") != []