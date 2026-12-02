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


def _list_in_definitions_pages():
    items = "\n".join(f"{i}. Option number {i} of the plan" for i in range(1, 10))   # a 1..9 list inside a definition
    return [
        f"""{HEADER}
1.
Preamble
Covers treatment in India.
2. Definitions
2.1. Standard Definitions
2.1.1. Plan means one of the following options:
{items}
3. Basis of Cover
3.1. Sum Insured
The sum insured is chosen at inception.
""",
        f"""{HEADER}
4. Exclusions
4.1. Standard Exclusions
4.1.1. Pre-existing Diseases (Code-Excl01):
a. Excluded for 36 months.
""",
    ]


def test_numbered_list_inside_a_clause_is_not_a_chain_of_sections():
    clauses, rejected, _ = cs.split_clauses(_list_in_definitions_pages())
    numbers = [c.number for c in clauses]
    assert numbers == ["1", "2", "2.1", "2.1.1", "3", "3.1", "4", "4.1", "4.1.1"], numbers
    plan = next(c for c in clauses if c.number == "2.1.1")
    assert any("Option number 9" in ln for _, ln in plan.body)       # the list stays inside 2.1.1


def test_numbered_items_render_as_items_and_huge_paragraphs_get_split():
    clauses, _, _ = cs.split_clauses(_list_in_definitions_pages())
    meta = {"doc_id": "demo", "insurer": "Demo", "plan": "P", "category": "policies"}
    recs = cs.build_records(clauses, meta, 350)
    plan = next(r for r in recs if r["clause_number"] == "2.1.1")
    assert "(1) Option number 1 of the plan" in plan["text"]
    big = cs.Clause("9", "Big", [("9", "Big")], 1, body=[(1, "Sentence number %d is here. " % i) for i in range(400)])
    parts = cs.clause_chunks(big, 100)
    assert len(parts) > 3 and max(cs.est_tokens(p["text"]) for p in parts) <= 130


def test_list_ending_at_next_section_number_does_not_steal_the_heading():
    items = "\n".join(f"{i}. Eye benefit {i}" for i in range(1, 6))        # a 5-item list right before real section 5
    pages = [f"""{HEADER}
1. Preamble
Text.
4. Coverage
4.1. Eye care
{items}
5. Exclusions
5.1. Standard Exclusions
5.1.1. Pre-existing Diseases (Code-Excl01):
a. Excluded for 36 months.
"""]
    clauses, _, _ = cs.split_clauses(pages, strict_start=False)
    five = next(c for c in clauses if c.number == "5")
    assert five.first_line == "Exclusions" and "5.1.1" in [c.number for c in clauses]


def test_sections_without_subsections_and_digit_titles():
    items = "\n".join(f"{i}. Option {i}" for i in range(1, 4))
    pages = [f"""{HEADER}
1. Preamble
Text.
2. Definitions
2.1. Standard Definitions
2.1.1. Hospital means a place.
3. Sum Insured(s)
{items}
4. Benefits
4.1. Room
Text.
5. Exclusions
5.1. Standard Exclusions
5.1.1. Pre-existing Diseases (Code-Excl01):
a. Excluded 36 months.
5.1.2. Specified waiting period (Code- Excl02)
a. Excluded 24 months.
f. List:
i. Hernia
ii. Piles
5.1.3. 30-day waiting period (Code- Excl03):
a. Excluded for 30 days.
6. Closing Terms
Text without subsections.
"""]
    clauses, _, _ = cs.split_clauses(pages)
    nums = [c.number for c in clauses]
    assert nums == ["1", "2", "2.1", "2.1.1", "3", "4", "4.1", "5", "5.1", "5.1.1", "5.1.2", "5.1.3", "6"], nums
    assert next(c for c in clauses if c.number == "5.1.3").first_line.startswith("30-day")


def test_lowercase_and_digit_titles_after_dotted_number():
    pages = [f"""{HEADER}
1. Preamble
Text.
4. Benefits
4.1. Surprise Benefit
Download the app.
4.2.  Second Medical Opinion
You can take a second opinion.
4.3.  e-Consultation
Unlimited e-consultations.
Optional Benefit:
4.4. Hospital Daily Cash
We will pay a fixed amount for each day of hospitalization for up to
4.5 months of cover is not a heading, it is a wrapped line.
"""]
    clauses, _, _ = cs.split_clauses(pages, strict_start=False)
    nums = [c.number for c in clauses]
    assert "4.3" in nums and "4.4" in nums and "4.5" not in nums, nums
    c = next(c for c in clauses if c.number == "4.3")
    assert c.first_line == "e-Consultation" and any("Optional Benefit" in ln for _, ln in c.body)


def test_exclusion_code_on_wrapped_heading_line():
    pages = [f"""{HEADER}
1. Preamble
Text.
3. Exclusions
3.1. Standard Exclusions
3.1.1. Treatment for alcoholism, drug or substance abuse or any addictive condition and
consequences thereof. (Code-Excl12)
a. Not covered.
3.1.2. Health hydros (Code-Excl13)
Not covered.
"""]
    clauses, _, _ = cs.split_clauses(pages, strict_start=False)
    recs = cs.build_records(clauses, {"doc_id": "d", "insurer": "I", "plan": "P"}, 350)
    codes = {r["clause_number"]: r["excl_code"] for r in recs}
    assert codes["3.1.1"] == "Excl12" and codes["3.1.2"] == "Excl13", codes


def test_ocr_l_repair_is_narrow():
    assert cs.fix_ocr_l("ln case of any grievance the lnsured Person of lndia, lf lnsurance (lnsured)") == \
        "In case of any grievance the Insured Person of India, If Insurance (Insured)"
    for keep in ("online self wolf elf", "https://www.nivabupa.com/lnk", "write to a@lnk.com", "ln-house is fine to skip"[3:]):
        assert cs.fix_ocr_l(keep) == keep, keep


def test_numbered_items_printed_on_one_line_and_grid_lists_stay_in_the_clause():
    page = f"""{HEADER}
1. Preamble
Text.
4. Benefits
4.1. Hospital
Text.
4.2. Modern treatments
4.2.1. We pay for the specified treatments, up to the plan limit,
1. Uterine Artery
Embolization
2. Uterine Artery Embolization and HIFU
3. Vaporisation of the prostrate
4. Stem cell therapy:
Hematopoietic stem cells
5. Balloon
Sinuplasty
6. Oral Chemotherapy 7. Robotic surgeries 8. Stereotactic radio Surgeries
9. Deep Brain
stimulation
4.3. Other
Text.
"""
    clauses, _, _ = cs.split_clauses([page], strict_start=False)
    assert [c.number for c in clauses] == ["1", "4", "4.1", "4.2", "4.2.1", "4.3"]
    recs = cs.build_records(clauses, {"doc_id": "d", "insurer": "I", "plan": "P"}, 350)
    text = next(r["text"] for r in recs if r["clause_number"] == "4.2.1")
    assert "(1) Uterine Artery Embolization" in text and "(5) Balloon Sinuplasty" in text
    assert "(6) Oral Chemotherapy\n(7) Robotic surgeries\n(8) Stereotactic radio Surgeries\n(9) Deep Brain stimulation" in text, text


def test_inline_numbering_split_only_on_the_exact_next_number():
    assert cs.split_inline_numbered(6, "Oral Chemotherapy 7. Robotic surgeries 8. Radio Surgeries") == \
        [(6, "Oral Chemotherapy"), (7, "Robotic surgeries"), (8, "Radio Surgeries")]
    assert cs.split_inline_numbered(3, "covers 2. lakh and 5. x") == [(3, "covers 2. lakh and 5. x")]
    assert cs.split_inline_numbered(3, "limit 4. lowercase word follows") == [(3, "limit 4. lowercase word follows")]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)