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


def test_multiline_letterhead_repeated_on_every_page_is_boilerplate():
    head = ["IRDA Reg. No. 115", "Mailing Address:", "Mumbai - 400 064.", "For Buy/ Renew queries Log on to www.x.com"]
    pages = [head + [f"body line {w} text", "a.", "Nil", f"last line {w} unique"]
             for w in "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()]
    bp = cs.find_boilerplate(pages)
    assert "Mailing Address:" in bp and "For Buy/ Renew queries Log on to www.x.com" in bp
    assert "a." not in bp and "Nil" not in bp                      # short repeated markers are never dropped
    assert not any("body line" in b for b in bp)


F, L = "\ue000", "\ue001"      # typesetting markers: line mostly bold / line starts in bold


def _icici_like():
    page1 = "\n".join([
        F + "b.", F + "PREAMBLE", "We agree to pay the benefits on the terms of this contract.",
        F + "c.", F + "DEFINITIONS",
        L + "For the purposes of this Policy, the terms specified below", "shall have the meaning set forth.",
        F + "i.", F + "Standard Definitions (Definitions whose wordings are", "specified by IRDAI)",
        L + "Accident means a sudden, unforeseen and involuntary", "event caused by external, visible and violent means",
        L + "Congenital Anomaly refers to a condition(s) which is", "present since birth.",
        F + "a.", L + "Internal Congenital Anomaly -Congenital anomaly", "which is not in the visible parts",
        F + "b.", L + "External Congenital Anomaly- Congenital anomaly", "which is in the visible parts",
        L + "Day Care Centre means any institution established for day care.", "a.", "has qualified nursing staff;",
        "b.", "has qualified medical practitioners in charge",
    ])
    page2 = "\n".join([
        F + "ii.", F + "Specific Definitions (Definitions other than those", F + "mentioned under c.i. above)",
        L + "Admission means Your admission in a Hospital as an inpatient.",
        F + "d.", F + "COVERAGE",
        F + "1. Hospitalization", "We will pay the expenses of hospitalization.",
        F + "2. Day Care Treatment", "We will pay day care expenses.",
        F + "3. Worldwide Cover", "We will cover the Insured Person for expenses outside India subject to:",
        "i.", "There will be a waiting period of 2 years.", "ii.", "A Co-payment of 10% will apply.",
        "a.", "Inpatient expenses only.",
    ])
    page3 = "\n".join([
        F + "e.", F + "EXCLUSIONS UNDER THE POLICY", L + "We will not be liable for any Deductible amount.",
        F + "i.", L + "Standard Exclusion (Exclusions for which standard", "wordings are specified by IRDAI)",
        F + "1.", L + "Code- Excl01: Pre-Existing Diseases",
        "a.", L + "Expenses related to the treatment of a pre-existing", "Disease shall be excluded for 24 months.",
        "b.", "In case of enhancement of sum insured the exclusion applies afresh.",
        F + "2.", F + "Code- Excl02: Specified Disease/Procedure waiting", F + "period/Specific Waiting Period.",
        "a.", "Expenses related to listed conditions shall be excluded.",
        F + "ii.", F + "Specific Exclusions", "We shall not be liable for the following.",
    ])
    return [page1, page2, page3]


def test_outline_mode_reads_bold_headings_and_ignores_regular_list_items():
    clauses, _, _, mode = cs.split_clauses_ex(_icici_like())
    assert mode == "outline"                                   # numbering alone finds far too few clauses
    nums = [c.number for c in clauses]
    assert nums == ["b", "c", "c.i", "c.i/accident", "c.i/congenital-anomaly", "c.i/day-care-centre",
                    "c.ii", "c.ii/admission", "d", "d.1", "d.2", "d.3", "e", "e.i", "e.i.1", "e.i.2", "e.ii"], nums


def test_outline_bold_sub_item_markers_do_not_pop_the_outline():
    clauses, rejected, _, _ = cs.split_clauses_ex(_icici_like(), mode="outline")
    anomaly = next(c for c in clauses if c.number == "c.i/congenital-anomaly")
    body = " ".join(t for _, t in anomaly.body)
    assert "a. Internal Congenital Anomaly" in body and "b. External Congenital Anomaly" in body
    assert any("Internal Congenital" in r[1] for r in rejected)    # diagnosed, not silently dropped


def test_outline_wrapped_headings_and_terms_are_joined():
    clauses = {c.number: c for c in cs.split_clauses_ex(_icici_like(), mode="outline")[0]}
    assert clauses["c.i"].first_line.endswith("specified by IRDAI)")
    assert clauses["c.ii"].first_line.endswith("mentioned under c.i. above)")
    assert clauses["e.i.2"].first_line.endswith("Waiting Period.")
    assert clauses["c.i"].path[-1][1].endswith("IRDAI)")


def test_outline_levels_come_from_nesting_and_numbers_restart_per_parent():
    clauses = {c.number: c for c in cs.split_clauses_ex(_icici_like(), mode="outline")[0]}
    assert [n for n, _ in clauses["e.i.1"].path] == ["e.", "i.", "1."]
    assert [n for n, _ in clauses["d.3"].path] == ["d.", "3."]
    items = " ".join(t for _, t in clauses["d.3"].body)
    assert "i. There will be a waiting period of 2 years." in items            # regular roman items stay inside the benefit
    assert "ii. A Co-payment of 10% will apply." in items and "a. Inpatient expenses only." in items


def test_outline_records_carry_exclusion_codes_and_unnumbered_terms_start_with_the_term():
    clauses = cs.split_clauses_ex(_icici_like(), mode="outline")[0]
    recs = cs.build_records(clauses, {"doc_id": "x", "insurer": "I", "plan": "P"}, 350)
    by = {r["clause_number"]: r for r in recs}
    assert by["e.i.1"]["excl_code"] == "Excl01" and by["e.i.2"]["excl_code"] == "Excl02"
    assert by["c.i/accident"]["text"].startswith("Accident means")
    assert by["e.i.1"]["section_path"][:2] == ["e. EXCLUSIONS UNDER THE POLICY", "i. Standard Exclusion (Exclusions for which standard wordings are specified by IRDAI)"]
    assert by["e.i.1"]["clause_title"].startswith("Code- Excl01: Pre-Existing")


def test_outline_nested_lists_of_the_same_kind_and_return_to_the_outer_level():
    page = "\n".join([
        F + "e.", F + "EXCLUSIONS UNDER THE POLICY",
        F + "i.", L + "Standard Exclusion (Exclusions for which standard", "wordings are specified by IRDAI)",
        F + "1.", L + "Code- Excl01: Pre-Existing Diseases", "a.", "Expenses related to the treatment of a PED.",
        F + "4.", F + "Code- Excl03: 30-day waiting period", "a.", "Expenses within 30 days are excluded.",
        F + "5.", F + "Permanent Exclusions",
        F + "i.", F + "Code- Excl04: Investigation & Evaluation", "a.", "Expenses for diagnostics only are excluded.",
        F + "ii.", F + "Code- Excl05: Exclusion Name: Rest Cure,", "rehabilitation and respite care",
        "a.", "Expenses related to enforced bed rest.", "i.", "Custodial care at home.", "ii.", "Services for the terminally ill.",
        F + "iii.", F + "Code- Excl06: Obesity/ Weight Control", "Expenses related to surgical treatment of obesity.",
        F + "ii.", F + "Specific Exclusions", "We shall not be liable for the following.",
    ])
    clauses = cs.split_clauses_ex([page], mode="outline")[0]
    assert [c.number for c in clauses] == ["e", "e.i", "e.i.1", "e.i.4", "e.i.5", "e.i.5.i", "e.i.5.ii",
                                           "e.i.5.iii", "e.ii"], [c.number for c in clauses]
    excl05 = next(c for c in clauses if c.number == "e.i.5.ii")
    assert excl05.first_line.endswith("rehabilitation and respite care")
    body = " ".join(t for _, t in excl05.body)
    assert "i. Custodial care at home." in body and "ii. Services for the terminally ill." in body   # regular items stay inside
    recs = cs.build_records(clauses, {"doc_id": "x"}, 350)
    assert {r["excl_code"] for r in recs if r["excl_code"]} == {"Excl01", "Excl03", "Excl04", "Excl05", "Excl06"}


def test_quality_report_flags_duplicates_missing_codes_and_uncovered_pages():
    clauses = cs.split_clauses_ex(_icici_like(), mode="outline")[0]
    recs = cs.build_records(clauses, {"doc_id": "x", "insurer": "I", "plan": "P"}, 350)
    recs.append(dict(recs[0]))                                         # a duplicated chunk id
    pages = _icici_like() + ["word " * 40]                              # page 4 has text but no chunk
    rep = cs.quality_report(recs, clauses, pages, [], [], [], [], "outline", 350)
    assert "Mode: outline" in rep and "Duplicate chunk ids: 1" in rep
    assert "Pages with no chunk (excluding near-blank pages): 1" in rep and "[4]" in rep
    assert "Exclusion codes: 2 of 18 found" in rep and "Excl03" in rep.split("not in this document:")[1]
    assert "median" in rep and "p90" in rep and "tiny" in rep


def test_outline_unnumbered_bold_title_followed_by_a_restarted_list_becomes_a_heading():
    page = "\n".join([
        F + "d.", F + "BENEFITS",
        F + "1. Inpatient Treatment", "We pay hospital expenses.",
        F + "2. Day Care", "We pay day care expenses.",
        F + "OPTIONAL COVERS", "Each optional cover is over and above the Annual Sum Insured.",
        F + "1.", F + "Hospital Daily Cash", "We pay a fixed amount per day.",
        F + "2.", F + "Convalescence Benefit", "We pay Rs. 10,000.",
        F + "e.", F + "EXCLUSIONS",
    ])
    clauses = cs.split_clauses_ex([page], mode="outline")[0]
    nums = [c.number for c in clauses]
    assert nums == ["d", "d.1", "d.2", "d.2.optional-covers", "d.2.optional-covers.1", "d.2.optional-covers.2", "e"], nums
    recs = cs.build_records(clauses, {"doc_id": "x"}, 350)
    assert len({r["chunk_id"] for r in recs}) == len(recs)                       # ids stay unique
    r = next(r for r in recs if r["clause_number"] == "d.2.optional-covers.2")
    assert r["section_path"][-3:] == ["OPTIONAL COVERS", "2. Convalescence Benefit", ] or "OPTIONAL COVERS" in r["section_path"]


def test_outline_sub_sections_inside_a_benefit_do_not_swallow_the_benefits_that_follow():
    I2 = chr(0xE100 + 2)                    # a line indented two steps from the column edge
    page = "\n".join([
        F + "d.", F + "BENEFITS",
        F + "1. Home Care", "We pay home care expenses.",
        F + "2. Wellness Program", "Earn points by staying active.",
        F + "A. Onboarding", F + I2 + "1.", F + "Register", "Register in the app.",
        F + I2 + "2.", F + "Link a device", "Link your device.",
        F + "B. Activities", F + I2 + "1.", F + "Walk", "Walk 10,000 steps.",
        F + I2 + "2.", F + "Run", "Run 5 km.", F + I2 + "3.", F + "Swim", "Swim 1 km.",
        F + "4. Loyalty Bonus", "We add a bonus every year.",      # 4 follows the sub-list's 3: only the indent tells them apart
        F + "5. Preventive Health Check-up", "Once per policy year.",
        F + "e.", F + "EXCLUSIONS",
    ])
    nums = [c.number for c in cs.split_clauses_ex([page], mode="outline")[0]]
    assert nums == ["d", "d.1", "d.2", "d.2.a-onboarding", "d.2.a-onboarding.1", "d.2.a-onboarding.2",
                    "d.2.b-activities", "d.2.b-activities.1", "d.2.b-activities.2", "d.2.b-activities.3",
                    "d.4", "d.5", "e"], nums


def test_indent_marker_is_parsed_and_survives_marker_joining():
    ln = cs.parse_line("\ue000" + chr(0xE100 + 3) + "iv.")
    assert (ln.bold, ln.ind, str(ln)) == (2, 3, "iv.")
    joined = cs.join_markers([ln, cs.parse_line("Standard Exclusion")])
    assert str(joined[0]) == "iv. Standard Exclusion" and joined[0].ind == 3 and joined[0].mb is True


def test_outline_heading_is_accepted_when_only_one_open_level_fits_whatever_its_indent():
    I1 = chr(0xE100 + 1)
    page = "\n".join([F + "e.", F + "EXCLUSIONS", F + "1. First exclusion", "text.", F + I1 + "2. Second exclusion", "text.",
                      F + "3. Third exclusion", "text."])
    nums = [c.number for c in cs.split_clauses_ex([page], mode="outline")[0]]
    assert nums == ["e", "e.1", "e.2", "e.3"], nums


def test_numbered_documents_stay_in_numbered_mode():
    text = "\n".join(["1. Definitions", "1.1. Accident means a sudden event.", "1.2. Hospital means a place.",
                      "2. Coverage", "2.1. Room rent is covered.", "2.2. ICU is covered.",
                      "3. Exclusions", "3.1. War is excluded.", "3.2. Nuclear risks are excluded."])
    clauses, _, _, mode = cs.split_clauses_ex([text, "", "", ""])
    assert mode == "numbered" and len(clauses) >= 8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)