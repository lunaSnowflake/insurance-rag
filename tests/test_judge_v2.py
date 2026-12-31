import json
import sys
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[1]
for sub in ("src/rag", "src/eval", "src"):
    sys.path.insert(0, str(R / sub))
import generate_answers as G
import judge_answers as J
import make_label_sheet as M
import prompts as PR

CH = dict(chunk_id="nb:6.2.2", doc_id="nb", insurer="Niva Bupa", plan="ReAssure 3.0", clause_number="6.2.2", clause_title="Risk loading",
          page_start=34, page_end=34, text="We will never ask for more than 100% for any condition.")


def item():
    return dict(id="q1", question="Q?", reference="REF", answer="ANS [1]", cited=[CH])


def test_header_matches_what_the_answerer_saw():
    shown = G.format_context([CH]).split("\n")[0]
    assert shown == "[1] " + M.excerpt_head(CH)
    assert M.cited_text([CH], header=True).split("\n")[0] == "[nb:6.2.2] " + M.excerpt_head(CH)
    assert "Niva Bupa ReAssure 3.0" in M.cited_text([CH], header=True)


def test_default_excerpt_text_is_unchanged_so_v1_and_the_label_sheet_do_not_move():
    old = f"[{CH['chunk_id']}] {CH['clause_number']} {CH['clause_title']}\n{CH['text']}"
    assert M.cited_text([CH]) == old == M.cited_text([CH], header=False)
    assert "Niva Bupa" not in M.cited_text([CH])


def test_v1_prompt_is_byte_for_byte_what_it_was_and_v2_adds_the_header():
    it = item()
    assert J.build_prompt(it) == J.build_prompt(it, "v1") == PR.JUDGE_ANSWER.format(question="Q?", reference="REF", answer="ANS [1]", excerpts=M.cited_text([CH]))
    v2 = J.build_prompt(it, "v2")
    assert "Niva Bupa ReAssure 3.0 | clause 6.2.2 | Risk loading | page 34" in v2 and "Niva Bupa" not in J.build_prompt(it, "v1")
    assert J.PROMPT is PR.JUDGE_ANSWER and J.PROMPT_ID == "0b4b8425" and J.PROMPT_IDS == {"v1": "0b4b8425", "v2": "e1ba3f9d"}


def fixture(tmp_path):
    recs = [dict(id="q1", type="lookup", language="en", question="Q?", gold_chunks=[CH["chunk_id"]], retrieved=[CH], gold_context=[CH])]
    c, a, g = tmp_path / "c.jsonl", tmp_path / "a.jsonl", tmp_path / "g.jsonl"
    c.write_text(json.dumps({"_meta": {}}) + "\n" + "\n".join(json.dumps(r) for r in recs))
    a.write_text(json.dumps({"_meta": {"model": "answerer", "prompt_id": "x"}}) + "\n" +
                 json.dumps({"id": "q1", "parsed": {"abstain": False, "answer": "ANS [1]", "citations": [1], "parse_ok": True}, "shown": [CH["chunk_id"]]}))
    g.write_text(json.dumps({"id": "q1", "reference_answer": "REF"}))
    return c, a, g


def run(tmp_path, monkeypatch, prompt_args, out):
    c, a, g = fixture(tmp_path)
    seen = []
    monkeypatch.setitem(G.PROVIDERS, "echo", (lambda m, k, p, **kw: (seen.append(p), '{"correct":"correct","faithful":true,"reason":"ok"}')[1], None))
    J.main(["--answers", str(a), "--contexts", str(c), "--golden", str(g), "--provider", "echo", "--model", "judge", "--out", str(out), "--pause", "0"] + prompt_args,
           sleep=lambda s: None)
    return seen


def test_main_uses_the_chosen_prompt_stores_its_id_and_refuses_to_mix(tmp_path, monkeypatch):
    out = tmp_path / "j.jsonl"
    seen = run(tmp_path, monkeypatch, ["--judge-prompt", "v2"], out)
    assert "Niva Bupa ReAssure 3.0 | clause 6.2.2" in seen[0] and "faithful: true only if EVERY factual claim" in seen[0]
    assert json.loads(out.read_text().splitlines()[0])["_meta"]["prompt_id"] == "e1ba3f9d"
    out1 = tmp_path / "j1.jsonl"
    seen1 = run(tmp_path, monkeypatch, [], out1)                                      # default = v1, as before
    assert "Niva Bupa ReAssure" not in seen1[0] and json.loads(out1.read_text().splitlines()[0])["_meta"]["prompt_id"] == "0b4b8425"
    with pytest.raises(SystemExit, match="prompt_id"):                                # a v1 judged file is never continued with v2
        run(tmp_path, monkeypatch, ["--judge-prompt", "v2"], out1)