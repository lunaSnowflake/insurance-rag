import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eval"))
import generate_answers as G
import judge_answers as J
import judge_partial as JP
import prompts as PR
import rewrite_queries as R

sha = lambda t: hashlib.sha256(t.encode()).hexdigest()[:8]  # noqa: E731


def test_prompt_ids_are_unchanged_so_saved_results_stay_valid():
    # these ids are stored in the answer and judged files already produced; moving the text must not change them
    assert sha(PR.ANSWER_V1) == "72a9695b" and sha(PR.ANSWER_V2) == "94e2ce9b"
    assert sha(PR.ANSWER_V3) == "b1f3216a"
    assert sha(PR.ANSWER_BATCH_V1) == "79f1a824"
    assert sha(PR.JUDGE_ANSWER_V2) == "e1ba3f9d"
    assert sha(PR.JUDGE_ANSWER) == "0b4b8425" and sha(PR.JUDGE_PARTIAL) == "a3b2a622"
    assert hashlib.sha1(PR.REWRITE.encode()).hexdigest()[:8] == "58ba0cc3"


def test_modules_use_the_texts_from_prompts_py():
    assert G.PROMPTS == {"v1": PR.ANSWER_V1, "v2": PR.ANSWER_V2, "v3": PR.ANSWER_V3}
    assert J.PROMPT is PR.JUDGE_ANSWER and JP.PROMPT is PR.JUDGE_PARTIAL and R.PROMPT is PR.REWRITE
    assert G.PROMPT_IDS == {"v1": "72a9695b", "v2": "94e2ce9b", "v3": "b1f3216a"}


def test_every_prompt_fills_in_with_its_fields_and_leaves_no_placeholder():
    fields = {"ANSWER_V1": dict(context="C", question="Q"), "ANSWER_V2": dict(context="C", question="Q"), "ANSWER_V3": dict(context="C", question="Q"), "ANSWER_BATCH_V1": dict(n=2, blocks="B"),
              "REWRITE": dict(question="Q"),
              "JUDGE_ANSWER": dict(question="Q", reference="R", answer="A", excerpts="E"),
              "JUDGE_ANSWER_V2": dict(question="Q", reference="R", answer="A", excerpts="E"),
              "JUDGE_PARTIAL": dict(question="Q", reference="R", answer="A", excerpts="E")}
    for name, kw in fields.items():
        out = getattr(PR, name).format(**kw)
        assert "{question}" not in out and "{context}" not in out and "{excerpts}" not in out, name


def test_all_prompts_are_listed_in_the_header_table():
    names = [n for n in dir(PR) if n.isupper()]
    for n in names:
        assert f"  {n}" in PR.__doc__, f"{n} is not described in the prompts.py header"


def test_v3_changes_only_rule_3_and_adds_the_example():
    a, b = PR.ANSWER_V1.split("\n"), PR.ANSWER_V3.split("\n")
    assert [l for l in a if l.startswith(("1. ", "2. ", "4. ", "5. ", "6. ", "7. "))] == \
        [l for l in b if l.startswith(("1. ", "2. ", "4. ", "5. ", "6. ", "7. "))]
    assert "do NOT abstain" in PR.ANSWER_V3 and "Example of rule 3b" in PR.ANSWER_V3
    import json
    ex = [l for l in b if l.startswith('{{"abstain": false, "answer": "Plan X')][0].replace("{{", "{").replace("}}", "}")
    assert json.loads(ex)["citations"] == [1]            # the example in the prompt is itself valid output


def test_judge_v2_changes_only_the_faithfulness_rule():
    a, b = PR.JUDGE_ANSWER.split("\n"), PR.JUDGE_ANSWER_V2.split("\n")
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(diff) == 1 and diff[0][0].startswith("2. faithful:") and diff[0][1].startswith("2. faithful:")   # correctness text is word for word v1
    assert "header" in diff[0][1] and "not a factual claim to check" in diff[0][1] and "the policy itself" in diff[0][1]