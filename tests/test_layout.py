"""Tests for src/ingest/layout.py: geometry only (no PDF needed).  Run: python tests/test_layout.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingest"))
import layout as lo  # noqa: E402
import clause_splitter as cs  # noqa: E402

W, H = 595.0, 842.0
MAIN = [f"Main column sentence number {i} continues the clause text here" for i in range(24)]
PANEL = ["Simplified for you", "We will cancel your policy, will", "not pay any claim, will not refund",
         "any premium paid, if", "• You withheld any information", "from us, whole or part",
         "Note: Non standard decisions are:", "o Loading – We ask for", "additional premium",
         "• Cause fraud of any kind"]


def column(texts, x0, x1, y_start=90, step=22):
    return [lo.Line(x0, y_start + i * step, x1, y_start + i * step + 11, t) for i, t in enumerate(texts)]


def test_right_panel_is_separated_even_when_drawn_in_the_middle_of_the_main_text():
    main, panel = column(MAIN, 72, 370), column(PANEL, 410, 560, y_start=200)
    stream = main[:10] + panel + main[10:]                       # panel drawn mid-clause: the real bug
    text, panels, info = lo.split_page(stream, W, H)
    assert info is not None and info.side == "right"
    assert "Simplified" not in text and "fraud" not in text
    assert [ln for ln in text.splitlines()] == MAIN              # main text intact and in order
    assert len(panels) == 1 and panels[0].startswith("Simplified for you")
    assert "\n• You withheld any information from us, whole or part" in panels[0]
    assert "\no Loading – We ask for additional premium" in panels[0]


def test_left_panel():
    stream = column(PANEL, 40, 190, y_start=200) + column(MAIN, 230, 540)
    text, panels, info = lo.split_page(stream, W, H)
    assert info is not None and info.side == "left" and "Simplified" not in text and len(panels) == 1


def test_two_equal_columns_are_not_a_panel():
    stream = column(MAIN, 50, 280) + column(MAIN, 315, 545)
    _, panels, info = lo.split_page(stream, W, H)
    assert info is None and panels == []


def test_full_width_page_is_untouched():
    stream = column(MAIN, 72, 520)
    text, panels, info = lo.split_page(stream, W, H)
    assert info is None and text.splitlines() == MAIN


def test_table_with_short_cell_column_is_not_a_panel():
    cells = ["12", "Rs 5,000", "NA", "10%", "30", "Yes"] * 4
    stream = column(MAIN, 72, 380) + column(cells, 450, 520)
    _, panels, info = lo.split_page(stream, W, H)
    assert info is None and panels == []


def test_two_panels_on_one_page_are_kept_apart():
    p2 = column(PANEL, 410, 560, y_start=500)
    stream = column(MAIN, 72, 370) + column(PANEL, 410, 560, y_start=100) + p2
    _, panels, _ = lo.split_page(stream, W, H)
    assert len(panels) == 2 and all(p.startswith("Simplified for you") for p in panels)


def test_line_crossing_the_gap_stays_in_main():
    stream = column(MAIN, 72, 370) + column(PANEL, 410, 560, y_start=200)
    stream.append(lo.Line(72, 700, 560, 711, "A full-width note that spans both columns of the page"))
    text, _, info = lo.split_page(stream, W, H)
    assert info is not None and "full-width note" in text


def test_panel_records_are_separate_non_authoritative_chunks():
    meta = {"doc_id": "d", "insurer": "Niva Bupa", "plan": "ReAssure 3.0"}
    recs = [{"chunk_type": "clause", "clause_number": "6.1.8", "page_start": 36, "page_end": 37},
            {"chunk_type": "clause", "clause_number": "6.1.7", "page_start": 36, "page_end": 36}]
    out = cs.build_panel_records([{"page": 36, "text": "Simplified for you\nWe will cancel your policy"}], recs, meta, 350)
    r = out[0]
    assert r["authoritative"] is False and r["chunk_type"] == "simplified_panel"
    assert r["adjacent_clauses"] == ["6.1.7", "6.1.8"] and "side panel, page 36" in r["embed_text"]


def test_three_column_row_number_table_is_not_a_panel():
    rows = []
    for c, (x0, x1) in enumerate([(30, 70), (75, 250), (260, 300)]):      # number | item pairs, like Annexure I
        rows += column([str(c * 20 + i + 1) for i in range(20)], x0, x1 - 150 if c == 0 else x0 + 20, step=30)
    items = column([f"Item name number {i} (not payable)" for i in range(20)], 75, 250, step=30)
    third = column([f"Another item number {i} (not payable)" for i in range(20)], 430, 565, step=30)
    _, panels, info = lo.split_page(rows + items + third, W, H)
    assert info is None and panels == []


def test_column_heading_is_merged_into_the_following_panel():
    stream = column(MAIN, 72, 370) + [lo.Line(410, 100, 540, 111, "What Does it Mean")] \
        + column(["Cancer is a disease where cells change", "and grow in an abnormal way. If left",
                  "untreated they can destroy tissue."], 410, 560, y_start=160)
    _, panels, info = lo.split_page(stream, W, H, min_lines=3)
    assert info is not None and len(panels) == 1 and panels[0].startswith("What Does it Mean\nCancer is a disease")


def test_indent_is_measured_from_each_columns_own_left_edge():
    L = lambda x, y, txt="x": lo.Line(x, y, x + 100, y + 10, txt)  # noqa: E731
    lines = [L(36, 100), L(54, 120), L(72, 140), L(304, 100), L(322, 120), L(340, 140), L(36, 800)]
    lo.assign_indents(lines, 595, 842)
    assert [l.ind for l in lines] == [0, 2, 4, 0, 2, 4, 0]
    assert lines[1].styled().startswith(chr(lo.IND_BASE + 2)) and lines[0].styled() == "x"


def test_document_wide_edges_keep_a_column_margin_stable_across_pages():
    L = lambda x, y: lo.Line(x, y, x + 100, y + 10, "x")  # noqa: E731
    p1 = [L(36, 100), L(304, 100), L(322, 120)]                  # right column has a flush-left line (x=304)
    p2 = [L(36, 100), L(322, 120), L(340, 140)]                  # ... this page's right column starts at 322
    edges = lo.doc_edges([lo.page_edges(p, 595, 842) for p in (p1, p2)])
    assert edges == {0: 36, 1: 304}
    lo.assign_indents(p2, 595, 842, edges)
    assert [l.ind for l in p2] == [0, 2, 4]                       # same level as '1.' on page 1 (322 -> 2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)