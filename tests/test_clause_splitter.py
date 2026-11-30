"""Regression tests for src/ingest/clause_splitter.py (synthetic text, same layout quirks as real policies).

Run:  python tests/test_clause_splitter.py      (or: pytest tests/)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingest"))
import clause_splitter as cs  # noqa: E402

HEADER = "Product Name: DemoCare Plus: Product UIN: ABCHLIP24001V012324"
PAGES = [
    # page 1: marker-only headings, definitions whose first line holds the text
    f"""{HEADER}
1.
Preamble
This policy covers treatment in India only.
2.
Definitions
2.1.   Standard Definitions:
2.1.1.   Hospital means an institution with at least ten
beds and a qualified nurse round the clock.
2.1.2.   Waiting Period means a period during which claims are not payable.
""",
    # page 2: exclusion code variants, letters then roman items, a wrapped line that starts with a number
    f"""{HEADER}
3. Exclusions
3.1.   Standard Exclusions
3.1.1.   Pre-existing Diseases (Code–Excl01):
a.
Treatment is excluded for
6 months of continuous cover after inception.
b. Cover resumes afterwards.
3.1.2.   Listed conditions (Code- Excl 02)
a.
Excluded for 24 months, except accidents.
b. Applies afresh on enhancement of sum insured.
c. Applies even if declared.
d. Reduced by prior portable cover.
e. See list below.
f. Also applies to the following:
g. Other conditions as listed:
h. Further:
i. Letter i, not a roman numeral.
j. List of conditions:
i.
Cataract
ii.
Hernia
""",
    f"""{HEADER}
iii. Piles
iv. Gallstones
v.
Fistula
3.2.   Specific Exclusions
3.2.1.   War and nuclear risks (Code-Excl09) are never covered.
""",
    f"""{HEADER}
4. Claims
4.1.   Claim notice must be given within 48 hours.
""",
]


def run(max_tokens=350):
    clauses, rejected, gaps = cs.split_clauses(PAGES)
    meta = {"doc_id": "demo", "insurer": "Demo", "plan": "DemoCare Plus", "category": "policies"}
    return clauses, rejected, cs.build_records(clauses, meta, max_tokens)


def test_header_removed_and_markers_joined():
    clauses, _, records = run()
    assert not any("Product UIN" in r["text"] for r in records)
    assert [c.number for c in clauses][:3] == ["1", "2", "2.1"]
    assert clauses[0].first_line == "Preamble"


def test_numbered_wrapped_line_is_not_a_heading():
    clauses, rejected, records = run()
    assert "3.1.1" in [c.number for c in clauses]
    assert "4" in [c.number for c in clauses] and "6" not in [c.number for c in clauses]
    text = next(r["text"] for r in records if r["clause_number"] == "3.1.1")
    assert "6 months of continuous cover" in text


def test_exclusion_codes_normalised():
    _, _, records = run()
    codes = {r["clause_number"]: r["excl_code"] for r in records}
    assert codes["3.1.1"] == "Excl01" and codes["3.1.2"] == "Excl02" and codes["3.2.1"] == "Excl09"


def test_letter_i_vs_roman_i_and_cross_page_items():
    _, _, records = run()
    text = next(r["text"] for r in records if r["clause_number"] == "3.1.2")
    assert "(i) Letter i, not a roman numeral." in text          # letter, after 'h'
    assert "  (i) Cataract" in text and "  (v) Fistula" in text  # roman, continues onto page 3
    r = next(r for r in records if r["clause_number"] == "3.1.2")
    assert (r["page_start"], r["page_end"]) == (2, 3)


def test_section_path_and_container_skipping():
    clauses, _, records = run()
    r = next(r for r in records if r["clause_number"] == "3.1.2")
    assert r["section_path"][0].startswith("3 Exclusions") and r["section_path"][-1].startswith("3.1.2")
    ids = {r["clause_number"] for r in records}
    assert "3.1" not in ids and "3.2" not in ids                  # headings with no text of their own


def test_long_clause_split_restates_context():
    _, _, records = run(max_tokens=40)
    parts = [r for r in records if r["clause_number"] == "3.1.2"]
    assert len(parts) > 1
    assert all(p["text"].startswith("3.1.2") for p in parts)
    assert any("(...) List of conditions:" in p["text"] and "  (i" in p["text"] for p in parts[1:])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)