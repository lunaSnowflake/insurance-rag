#!/usr/bin/env python3
"""EXPERIMENT (Run 16): answer several questions in ONE model call, to fit a daily request limit (for example 20 requests a day on a free key).

    python src/rag/generate_answers_batch.py --contexts data/eval/contexts/dev_v6_top5.jsonl --ids data/eval/judge/model_sample_60.txt \
        --provider gemini --model gemini-helium --key-env GEMINI_API_KEY_FREE --batch-size 10 \
        --out data/eval/answers/dev_v6_retrieved_ghelium_batch10.jsonl

Same inputs as generate_answers.py (saved contexts, numbered excerpts per question) and the same rules 1-7 (prompt ANSWER_BATCH_V1 copies
ANSWER_V1's rules word for word). Only the framing differs: the model gets B independent questions, each with its own excerpts numbered from [1],
and returns a JSON list with one object per question id. The saved records have the same fields as generate_answers.py, so judge_answers.py,
compare_judged.py, flip_analysis.py and the grounding check read the file unchanged. Extra fields: `batch` (call number) and `batch_n`.
`ms` is the call time divided by the questions in it (amortised); `batch_ms` is the whole call.

Why this is an experiment and not a replacement: batching changes what the model sees (prompt, position of the question, other questions
nearby). Results from this script are never mixed into headline numbers; Run 16 in docs/RUNLOG.md says what has to hold before it is trusted
for even exploratory runs. Production would answer one question per call.

Safety nets: a batch whose reply is cut off at the output limit is split in halves and asked again (down to one question); questions
missing or malformed in a reply are asked again in a smaller batch (--format-retries); a request-limit error stops the run and the same
command resumes it (finished questions are saved after every call). One key per run, never switched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import generate_answers as G  # noqa: E402
import prompts as PR  # noqa: E402
import rewrite_queries as _rq  # noqa: E402
from _env import KeyPool, call_with_pool, load_env  # noqa: E402
from _progress import progress, write  # noqa: E402

PROMPT = PR.ANSWER_BATCH_V1
PROMPT_ID = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
MAX_TOKENS = 32768          # one call answers B questions and its hidden thinking counts too
TPM_WARN = 200_000          # tokens per minute on the free tier is 250k; warn before a call gets near it


def build_block(rec, chunks):
    return f"=== Question id: {rec['id']} ===\nPolicy excerpts:\n{G.format_context(chunks)}\n\nQuestion: {rec['question']}"


def build_prompt(blocks_and_recs):
    return PROMPT.format(n=len(blocks_and_recs), blocks="\n\n".join(blocks_and_recs))


def est_tokens(text):
    return int(len(text.split()) * 1.6)         # rough: words x 1.6 for English and Roman-letter Hindi


def parse_batch(text, n_chunks):
    """text: the model's reply. n_chunks: {question id: number of excerpts shown}. -> {id: parsed} for the ids found in the reply.
    A question is parsed with generate_answers.parse_answer, so a bad object for one id never affects the others. Ids not asked for are
    ignored; the first object for an id wins."""
    t = G._FENCE.sub("", (text or "").strip())
    a, b = t.find("["), t.rfind("]")
    try:
        items = json.loads(t[a:b + 1]) if 0 <= a < b else []
    except ValueError:
        items = []
    out = {}
    for it in items if isinstance(items, list) else []:
        qid = it.get("id") if isinstance(it, dict) else None
        if qid in n_chunks and qid not in out:
            out[qid] = G.parse_answer(json.dumps({k: v for k, v in it.items() if k != "id"}), n_chunks[qid])
            out[qid]["_raw"] = json.dumps(it, ensure_ascii=False)
    return out


def answer_batch(recs, mode, call, fmt_retries, depth=0):
    """Ask `recs` in one call. -> {id: (parsed, raw_text, attempts)}, call_log list of (n_questions, ms, tokens_est, finish)."""
    shown = {r["id"]: G.chunks_for(r, mode) for r in recs}
    got, log = {}, []
    pending = list(recs)
    for attempt in range(1, fmt_retries + 2):
        if not pending:
            break
        prompt = build_prompt([build_block(r, shown[r["id"]]) for r in pending])
        t0 = time.perf_counter()
        G.LAST["finish"] = None
        try:
            raw = call(prompt)
        except G.Truncated:
            if len(pending) == 1:
                raise
            h = len(pending) // 2
            r1, l1 = answer_batch(pending[:h], mode, call, fmt_retries, depth + 1)
            r2, l2 = answer_batch(pending[h:], mode, call, fmt_retries, depth + 1)
            got.update(r1)
            got.update(r2)
            return got, log + l1 + l2
        log.append((len(pending), (time.perf_counter() - t0) * 1000, est_tokens(prompt), G.LAST["finish"]))
        parsed = parse_batch(raw, {r["id"]: len(shown[r["id"]]) for r in pending})
        for r in pending:
            p = parsed.get(r["id"])
            if p and p["parse_ok"]:
                got[r["id"]] = (p, p.pop("_raw"), attempt)
        pending = [r for r in pending if r["id"] not in got]
        if pending and attempt == fmt_retries + 1:
            for r in pending:
                p = parsed.get(r["id"]) or {"abstain": False, "answer": "", "citations": [], "bad_citations": [], "parse_ok": False}
                p.pop("_raw", None)
                got[r["id"]] = (p, (raw or "")[:500], attempt)
    return got, log


def main(argv=None, sleep=time.sleep):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=Path)
    ap.add_argument("--provider", required=True, choices=list(G.PROVIDERS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--context", default="retrieved", choices=["retrieved", "gold"])
    ap.add_argument("--batch-size", type=int, required=True, help="questions per call")
    ap.add_argument("--key-env", default=None, help="variable holding the key for this run (one key per run, never switched)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="at most this many questions this run")
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--format-retries", type=int, default=2)
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    if a.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2 (one question per call is generate_answers.py)")
    cmeta, recs = G.load_contexts(a.contexts)
    if cmeta.get("split") == "test" and not a.allow_test:
        raise SystemExit("refusing a test-split context file without --allow-test (final run only)")
    if a.ids:
        want = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip() and not l.startswith("#")}
        recs = [r for r in recs if r["id"] in want]
        print(f"--ids: {len(recs)} of {len(want)} listed questions are in {a.contexts.name}")
    fn, env = G.PROVIDERS[a.provider]
    if a.provider != "echo" and not a.model:
        raise SystemExit("--model is required")
    # env = a.key_env or env
    pool = KeyPool(env) if env else KeyPool("_NO_KEY_", {"_NO_KEY_": "x"})
    if env and not len(pool):
        raise SystemExit(f"set {env}")
    model = a.model or "echo"
    print(f"{a.provider}: {pool.describe()}" if env else f"{a.provider}: no key needed")
    meta = {"provider": a.provider, "model": model, "prompt_id": PROMPT_ID, "prompt_version": "batch-v1", "batch_size": a.batch_size,
            "temperature": G.TEMPERATURE, "max_tokens": a.max_tokens, "context": a.context, "contexts_file": a.contexts.name,
            "pipeline": cmeta.get("pipeline"), "split": cmeta.get("split"), "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    old, done = G.load_answers(a.out)
    for k in ("provider", "model", "prompt_id", "context", "contexts_file", "batch_size"):
        if old and old.get(k) != meta[k]:
            raise SystemExit(f"{a.out} was made with {k}={old.get(k)!r}, now {meta[k]!r}; use a new --out file")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not old:
        a.out.write_text(json.dumps({"_meta": meta}) + "\n", encoding="utf-8")
    todo = [r for r in recs if r["id"] not in done][:a.limit]
    batches = [todo[i:i + a.batch_size] for i in range(0, len(todo), a.batch_size)]
    print(f"prompt batch-v1 ({PROMPT_ID})  model={model}  context={a.context}  batch size {a.batch_size}: {len(done)} done, "
          f"{len(todo)} to do in {len(batches)} calls")
    n_call = max([d.get("batch", 0) for d in done.values()] + [0])
    with open(a.out, "a", encoding="utf-8") as f:
        for b in progress(batches, desc="calls", total=len(batches), unit="call"):
            _rq.KEY_TAG["tail"] = pool.tail if env else ""

            def call(prompt, _fn=fn):
                if est_tokens(prompt) > TPM_WARN:
                    write(f"  warning: this call is about {est_tokens(prompt):,} tokens, near the 250k per minute limit of a free key")
                return call_with_pool(pool, _fn, model, prompt, announce=write, wait=sleep, sleep=sleep, max_tokens=a.max_tokens)
            try:
                got, log = answer_batch(b, a.context, call, a.format_retries)
            except (RuntimeError, ValueError) as e:
                raise SystemExit(f"stopped before {b[0]['id']} (key {pool.tail}): {e}\nfinished calls are saved in {a.out}; "
                                 "run the same command again to resume (a daily request limit resets the next day).")
            n_call += 1
            total_ms = sum(x[1] for x in log)
            for r in b:
                p, raw, attempts = got[r["id"]]
                shown = G.chunks_for(r, a.context)
                f.write(json.dumps({"id": r["id"], "raw": raw, "parsed": p, "shown": [c["chunk_id"] for c in shown],
                                    "ms": round(total_ms / len(b), 1), "batch_ms": round(total_ms, 1), "batch": n_call, "batch_n": len(b),
                                    "calls_for_this_batch": len(log), "max_tokens": a.max_tokens, "attempts": attempts,
                                    "key": pool.tail if env else None}, ensure_ascii=False) + "\n")
            f.flush()
            sleep(a.pause)
    _, done = G.load_answers(a.out)
    scores = [G.score(r, G.chunks_for(r, a.context), done[r["id"]]["parsed"]) for r in recs if r["id"] in done]
    G.print_summary(f"{model} / {a.context} context / batch-v1 {PROMPT_ID} / {a.batch_size} per call", G.summarise(scores))
    if done:
        ms = [d["ms"] for d in done.values()]
        calls = len({d["batch"] for d in done.values()})
        bad = sum(not d["parsed"]["parse_ok"] for d in done.values())
        print(f"  {len(done)} answers from {calls} calls; mean {sum(ms) / len(ms):.0f} ms per answer (amortised); {bad} replies not usable")


if __name__ == "__main__":
    main()