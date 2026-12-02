"""Tests for src/ingest/tables.py and the table path of clause_splitter (no PDF needed).
Run: python tests/test_tables.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingest"))
import tables as tb  # noqa: E402
import layout as lo  # noqa: E402
import clause_splitter as cs  # noqa: E402

HDR6 = ["Sl. No.", "Item", "Sl. No.", "Item", "Sl. No.", "Item"]       # Annexure I, page 46 of ReAssure 3.0
ROWS6 = [["1", "BABY FOOD", "24", "ATTENDANT CHARGES", "47", "LUMBO SACRAL BELT"],
         ["2", "BABY UTILITIES CHARGES", "25", "EXTRA DIET OF PATIENT", "48", "NIMBUS BED OR WATER OR AIR BED CHARGES"],
         ["3", "BEAUTY SERVICES", "26", "BIRTH CERTIFICATE", "49", "AMBULANCE COLLAR"]]
HDR4 = ["S. No.", "List of Critical Illness", "Definition", "What Does it Mean"]   # page 54
CI_ROW = ["1", "Cancer of Specified Severity", "I. A malignant tumor characterized by the uncontrolled growth.",
          "Cancer is a disease where cells change and grow in an abnormal way."]


def test_clean_cell_joins_lines_and_repairs_allcaps_hyphenation():
    assert tb.clean_cell("FOOD CHARGES (OTHER\nTHAN PATIENT's DIET PRO-\nVIDED BY HOSPITAL)") == \
        "FOOD CHARGES (OTHER THAN PATIENT's DIET PROVIDED BY HOSPITAL)"
    assert tb.clean_cell("Non-\nprescription") == "Non- prescription"        # mixed case: left alone
    assert tb.clean_cell(None) == ""


def test_header_detection_and_carry_over_to_the_next_page():
    hdr, body, cont = tb.resolve_header([HDR4, CI_ROW], None)
    assert hdr == HDR4 and body == [CI_ROW] and cont is False
    hdr2, body2, cont2 = tb.resolve_header([["2", "Heart Attack", "Def...", "Expl..."]], HDR4)
    assert hdr2 == HDR4 and cont2 is True and len(body2) == 1               # no header on the continuation page
    assert tb.resolve_header([["2", "a", "b"]], HDR4)[0] is None            # column count differs: no carry


def test_repeated_pair_header_is_read_as_one_numbered_list():
    header, entries = tb.unfold_repeated(HDR6, ROWS6)
    assert header == ["Sl. No.", "Item"]
    assert [e[0] for e in entries] == ["1", "2", "3", "24", "25", "26", "47", "48", "49"]    # numeric order
    assert tb.render_row(header, entries[3]) == "24. ATTENDANT CHARGES"
    assert tb.unfold_repeated(HDR4, [CI_ROW])[0] == HDR4                    # ordinary header untouched


def test_definition_row_keeps_column_labels():
    text = tb.render_row(HDR4, CI_ROW)
    assert text.startswith("[Row 1] List of Critical Illness: Cancer of Specified Severity")
    assert "\nDefinition: I. A malignant tumor" in text and "\nWhat Does it Mean: Cancer is a disease" in text


def test_pack_rows_packs_short_rows_and_splits_long_ones_with_label():
    short = [f"{i}. ITEM NUMBER {i}" for i in range(1, 61)]
    chunks = tb.pack_rows("Annexure I - List I", short, 120)
    assert 2 <= len(chunks) < 20 and all(c.startswith("Annexure I - List I\n") for c in chunks)
    assert sum(c.count("ITEM NUMBER") for c in chunks) == 60 and all(tb.est_tokens(c) <= 120 for c in chunks)
    long_row = "[Row 7] Illness: Kidney Failure\nDefinition: " + " ".join(f"Sentence {i} of the definition." for i in range(80))
    parts = tb.pack_rows("CI", [long_row], 100)
    assert len(parts) > 2 and all("[Row 7] Illness: Kidney Failure" in p for p in parts)


def _line(x0, y0, x1, text):
    return lo.Line(x0, y0, x1, y0 + 11, text)


def test_process_page_removes_table_lines_and_finds_the_title():
    prose = [_line(72, 100 + i * 20, 520, f"Ordinary clause sentence number {i} on this page") for i in range(5)]
    title = [_line(72, 300, 400, "Annexure II - List of Critical Illness")]
    inside = [_line(60, 340 + i * 20, 500, f"cell text {i}") for i in range(6)]
    t = tb.Table(54, (23.0, 330.0, 572.0, 600.0), [HDR4, CI_ROW])
    state = {}
    main, panels = cs.process_page(54, prose + title + inside, 595, 842, [t], True, state)
    assert "cell text" not in main and "Ordinary clause sentence number 0" in main
    assert t.title == "Annexure II - List of Critical Illness" and t.header == HDR4 and panels == []
    t2 = tb.Table(55, (23.0, 100.0, 572.0, 400.0), [["2", "Heart Attack", "Def", "Expl"]])
    cs.process_page(55, [], 595, 842, [t2], True, state)
    assert t2.continued and t2.header == HDR4 and t2.title == "Annexure II - List of Critical Illness"
    cs.process_page(56, [], 595, 842, [], True, state)
    assert state["header"] is None                                          # a page without tables resets the carry


def test_table_records_have_path_title_and_flags():
    meta = {"doc_id": "d", "insurer": "Niva Bupa", "plan": "ReAssure 3.0"}
    clause = cs.Clause("7", "Coverage Standards & Protocols", [("7", "Coverage Standards & Protocols")], 44)
    t = tb.Table(46, (0, 0, 1, 1), ROWS6, title="Annexure I - List I - Expenses not covered")
    t.header, t.body = tb.unfold_repeated(HDR6, ROWS6)
    recs = cs.build_table_records([t], [clause], meta, 350)
    r = recs[0]
    assert r["chunk_type"] == "table" and r["authoritative"] is True and r["chunk_id"] == "d:table-p46-1"
    assert r["section_path"] == ["7 Coverage Standards & Protocols"] and "24. ATTENDANT CHARGES" in r["text"]
    assert r["embed_text"].startswith("ReAssure 3.0 (Niva Bupa) | 7 Coverage Standards & Protocols > Annexure I")


def test_title_is_only_the_heading_like_lines_directly_above():
    # clause 4.9: body text, then the label "Policy Period: 1 year", then the table
    ls = [_line(72, 100, 520, "Renewal discount is computed based on the health score on 90 days before the due date of renewal."),
          _line(72, 115, 520, "These points are not lost and will be considered for the next policy year."),
          _line(72, 132, 200, "Policy Period: 1 year")]
    title, anchor = tb.title_above(ls, (23.0, 150.0, 572.0, 300.0))
    assert title == "Policy Period: 1 year" and anchor == "Policy Period: 1 year"
    # two-line annexure heading is kept whole (wrapped line + sub-heading), body text above it is not
    ls = [_line(72, 60, 520, "Some paragraph that ends a sentence and is not a heading at all."),
          _line(72, 100, 520, "Annexure I - The expenses that are not covered or subsumed into room charges / procedure charges / costs of"),
          _line(72, 112, 200, "treatment"), _line(72, 126, 300, "List I - Expenses not covered")]
    title, _ = tb.title_above(ls, (23.0, 145.0, 572.0, 700.0))
    assert title.startswith("Annexure I - The expenses") and title.endswith("List I - Expenses not covered")
    assert "paragraph" not in title
    # a long wrapped paragraph without a final period is not a title either
    long = [_line(72, 120, 520, "word " * 60)]
    assert tb.title_above(long, (23.0, 135.0, 572.0, 300.0))[0] == ""
    # the repeated page header is skipped; a far-away line (big vertical gap) is not part of the title
    ls = [_line(72, 20, 520, "Product Name: X: Product UIN: ABCHLIP24001V012324"), _line(72, 400, 300, "Table heading")]
    assert tb.title_above(ls, (23.0, 420.0, 572.0, 700.0), skip=lambda x: x.startswith("Product Name"))[0] == "Table heading"
    assert tb.title_above(ls, (23.0, 700.0, 572.0, 800.0))[0] == ""


def test_numbered_grid_is_a_list_not_a_table():
    grid = [["1. Uterine Artery Embolization and HIFU", "2. Uterine Artery Embolization and HIFU",
             "3. Vaporisation of the prostrate", "4. Stem cell therapy"],
            ["5. Balloon Sinuplasty", "6. Oral Chemotherapy", "7. Robotic surgeries", "8. Stereotactic radio Surgeries"],
            ["9. Deep Brain stimulation", "10. Intra vitreal injections", "11. Bronchical Thermoplasty", "12. IONM"]]
    assert tb.is_list_grid(grid) is True
    assert tb.is_list_grid([HDR6] + ROWS6) is False                       # Sl. No. | Item annexure
    assert tb.is_list_grid([HDR4, CI_ROW]) is False
    assert tb.is_list_grid([["1. Cataract", "24 months"], ["2. Hernia", "24 months"]]) is False


def test_numeric_looking_first_row_is_data_so_the_header_carries_over():
    ppd = ["Condition for Permanent Partial Disability", "% of Accidental Death Sum Insured"]
    assert tb.is_header_row(["Each other toe", "2%"]) is False
    hdr, body, cont = tb.resolve_header([["Each other toe", "2%"], ["Little finger", "1%"]], ppd)
    assert hdr == ppd and cont is True and len(body) == 2
    assert tb.is_header_row(ppd) is True and tb.is_header_row(["Base Sum Insured", "1st paid Claim"]) is True


def test_headerless_rows_are_plain_cells():
    assert tb.render_row(None, ["Health score 1000", "5% discount", ""]) == "Health score 1000 | 5% discount"


def test_a_new_table_does_not_inherit_the_previous_tables_title():
    state = {}
    t1 = tb.Table(53, (23.0, 130.0, 572.0, 600.0), [["S.No", "Test Name"], ["1", "CBC"]])
    cs.process_page(53, [_line(72, 100, 520, "Annexure III - List for Annual Health Checkups")], 595, 842, [t1], True, state)
    assert t1.title == "Annexure III - List for Annual Health Checkups"
    t2 = tb.Table(54, (23.0, 100.0, 572.0, 600.0), [HDR4, CI_ROW])          # different table, no title text on its page
    cs.process_page(54, [], 595, 842, [t2], True, state)
    assert t2.title == "" and t2.continued is False
    t3 = tb.Table(55, (23.0, 100.0, 572.0, 600.0), [["2", "Heart Attack", "Def", "Expl"]])
    cs.process_page(55, [], 595, 842, [t3], True, state)
    assert t3.continued is True and t3.title == ""                          # continuation of t2, not of t1
    meta = {"doc_id": "d", "insurer": "I", "plan": "P"}
    t2.header, t2.body = tb.unfold_repeated(HDR4, [CI_ROW])
    rec = cs.build_table_records([t2], [cs.Clause("7", "Coverage", [("7", "Coverage")], 44)], meta, 350)[0]
    assert rec["clause_title"].startswith("Table (S. No., List of Critical Illness, Definition")


def test_table_belongs_to_the_clause_that_holds_the_line_above_it():
    c48 = cs.Clause("4.8", "Booster+", [("4", "Benefits"), ("4.8", "Booster+")], 9,
                    body=[(9, "Some text."), (9, "Policy Period: 1 year")])
    c49 = cs.Clause("4.9", "Live Healthy", [("4", "Benefits"), ("4.9", "Live Healthy")], 9, body=[(9, "Walk and earn.")])
    c410 = cs.Clause("4.10", "Surprise Benefit", [("4", "Benefits"), ("4.10", "Surprise Benefit")], 10)
    t = tb.Table(9, (0, 0, 1, 1), [], anchor="Policy Period: 1 year")
    assert cs.owner_clause(t, [c48, c49, c410]).number == "4.8"             # not the last clause on the page
    top = tb.Table(10, (0, 0, 1, 1), [], anchor="")                          # continues from the previous page
    assert cs.owner_clause(top, [c48, c49, c410]).number == "4.9"
    heading = tb.Table(10, (0, 0, 1, 1), [], anchor="4.10. Surprise Benefit")
    assert cs.owner_clause(heading, [c48, c49, c410]).number == "4.10"


def test_title_stops_at_a_clause_heading():
    ls = [_line(72, 100, 520, "renewal"), _line(72, 114, 300, "4.50. Vaccination Cover"),
          _line(72, 128, 520, "We will pay for the following vaccinations through")]
    title, _ = tb.title_above(ls, (23.0, 145.0, 572.0, 600.0))
    assert title == "4.50. Vaccination Cover We will pay for the following vaccinations through"


def test_owner_when_the_clause_started_on_an_earlier_page_and_others_start_below_the_table():
    c49 = cs.Clause("4.9", "Live Healthy", [("4", "Benefits"), ("4.9", "Live Healthy")], 10,
                    body=[(10, "Walk and earn."), (14, "Policy Period: 5 years")])
    c410 = cs.Clause("4.10", "Surprise Benefit", [("4", "Benefits"), ("4.10", "Surprise Benefit")], 14)
    c413 = cs.Clause("4.13", "Hospital Daily Cash", [("4", "Benefits"), ("4.13", "Hospital Daily Cash")], 14)
    t = tb.Table(14, (0, 0, 1, 1), [], anchor="Policy Period: 5 years")
    assert cs.owner_clause(t, [c49, c410, c413]).number == "4.9"


def test_wrapped_cell_row_is_folded_into_the_row_above():
    rows = [["Base", "Paid", "Balance", "Claim"],
            ["10 Lakh", "15 Lakh", "Nil", "10 Lakh"],
            ["", "10 Lakhs from Base and 5 from ReAssure", "", ""]]
    out = tb.merge_split_rows(rows)
    assert len(out) == 2 and out[1][1] == "15 Lakh 10 Lakhs from Base and 5 from ReAssure"


def test_blank_first_cell_in_a_two_column_table_is_not_merged():
    rows = [["Office", "Jurisdiction"], ["Ahmedabad", "Gujarat"], ["", "Dadra"]]
    assert tb.merge_split_rows(rows) == rows


def test_wrapped_word_hyphen_is_resolved_from_the_documents_own_spelling():
    v = tb.build_vocab(["Base Sum Insured and ReAssure+ Forever apply. Balance is Nil. Co-payment applies."])
    assert tb.repair_wraps("Base Sum In- sured", v) == "Base Sum Insured"
    assert tb.repair_wraps("ReAs- sure+ is already trig- gered", v) == "ReAssure+ is already trig- gered"
    assert tb.repair_wraps("Bal- ance", v) == "Balance"
    assert tb.repair_wraps("Co- payment", v) == "Co-payment"


def test_short_label_line_ending_in_a_full_stop_is_still_a_title():
    L = lambda t, y: lo.Line(60, y, 300, y + 10, t)  # noqa: E731
    lines = [L("Maximum amount is up to Base Sum Insured and nothing more than that.", 100),
             L("Year 1: Once the Policy is bought.", 150)]
    title, _ = tb.title_above(lines, (60, 170, 500, 300))
    assert title == "Year 1: Once the Policy is bought."
    lines = [L("Renewal discount is computed based on the health score in 90 days.", 150)]
    assert tb.title_above(lines, (60, 170, 500, 300))[0] == ""


def test_title_is_not_taken_from_wrapped_paragraph_text_or_list_items():
    L = lambda txt, y, b=0: lo.Line(60, y, 300, y + 10, txt, b)  # noqa: E731
    box = (60, 170, 500, 300)
    assert tb.title_above([L("respect of Hospitalization of the Insured Person for the bel", 150)], box)[0] == ""
    assert tb.title_above([L("viii. The Cumulative Bonus shall be reduced in the same pro", 150)], box)[0] == ""
    assert tb.title_above([L("Person in the proposal form. The premium that would be", 150)], box)[0] == ""
    assert tb.title_above([L("List II- Items that are to be subsumed into Room Charges", 150)], box)[0].startswith("List II")
    assert tb.title_above([L("4.50. Vaccination Cover We will pay for the following", 150)], box)[0].startswith("4.50.")


def test_bold_caption_does_not_extend_into_the_regular_paragraph_above():
    L = lambda txt, y, b=0: lo.Line(60, y, 300, y + 10, txt, b)  # noqa: E731
    lines = [L("Premium is payable as shown in the table", 128, 0), L("Table A: Journey of earning points", 150, 2)]
    assert tb.title_above(lines, (60, 170, 500, 300))[0] == "Table A: Journey of earning points"


def test_paragraph_tail_is_not_a_title():
    L = lambda txt, y: lo.Line(60, y, 300, y + 10, txt)  # noqa: E731
    box = (60, 170, 500, 300)
    assert tb.title_above([L("Policy.", 150)], box)[0] == ""
    assert tb.title_above([L("Central Statistical Organisation (CSO).", 150)], box)[0] == ""
    assert tb.title_above([L("Year 1: Once the Policy is bought.", 150)], box)[0] == "Year 1: Once the Policy is bought."


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)