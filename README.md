# Hinglish Health-Insurance RAG: an evaluation-first project

A question-answering system over **public** Indian health-insurance documents (policy wordings and IRDAI regulations).
Customers ask in English, Hindi and Hinglish; answers must cite the clause, and the system must refuse when the document does
not say. Every component has to earn its place with a row in an ablation table. Nothing here uses data from any employer;
all sources are public (`data/raw/sources.csv`).

> **Status:** retrieval, answer generation and the LLM judge are built and measured on the **dev split** (339 questions).
> The **test split (128 questions) has not been run**. Two insurers only (Niva Bupa ReAssure 3.0, ICICI Lombard Complete
> Health); nothing is claimed beyond them. The serving layer and demo are not built yet.
> Full numbers, method notes and the history of every run: [docs/RUNLOG.md](docs/RUNLOG.md).

## How it works

```
 policy PDFs (2 insurers)
        |  layout-aware ingestion (numbered / outline mode, tables, side panels)
        v
 clause chunks + breadcrumb ("ReAssure 3.0 | 6 General Terms > 6.1.1 Free Look")
        |
        +--> BM25 ----------+
        |                   +--> RRF fusion (k0 = 60, depth 50) --> cross-encoder rerank (bge-reranker-v2-m3, top 20)
        +--> BGE-M3 dense --+                                                  |
                                                                               v top 5 chunks
                                             answer model -> JSON {abstain, answer, citations}
                                                                               |
                                    code checks: citations exist, number grounding ("is every figure in the cited text?")
                                                                               v
                                                     answer with clause citations, or "the policy text does not say this"

 evaluation: golden set (467 questions, dev/test) -> retrieval metrics + bootstrap ranges;
             generation checks; LLM judge (different vendor from the answer model), calibrated on hand labels
```

### Current best configuration and where it stands (dev split, 339 questions; the test split is untouched)

| Part | Setting |
|---|---|
| Chunks | clause-aware, embedded with the breadcrumb (`embed_text`), BGE-M3 |
| Retrieval | BM25 + dense fused with RRF (k0 = 60, depth 50), top 20 re-sorted by bge-reranker-v2-m3, **top 5 shown** (no insurer scope, no query rewrite) |
| Answer model | `gemini-helium`, prompt v1, one question per call, JSON `{abstain, answer, citations}` |
| Checks and judge | citation and number-grounding checks in code; judge gpt-oss-120b (prompt v1), calibrated on hand labels |

| Question group | n | Answered | Abstained | Of the answers given | Retrieval in the top 5 |
|---|---|---|---|---|---|
| Answerable | 251 | 204 (0.81) | 47 (0.19) | correct 137 (0.67), partial 42 (0.21), wrong 25 (0.12); faithful 0.93 | any gold clause 0.85; all gold clauses 0.49 |
| Not in the policy (trap) | 54 | 8 (0.15), wrong | 46 (0.85), right | - | - |
| Partly answerable | 34 | 11 | 23 (0.68) | judged good 0.26 (partial-aware judge) | - |

Reading the answerable row against all 251: correct 0.55, correct or partial 0.71. The answer quality depends on what the model is shown: with all gold clauses in the top 5 it is correct 0.89 of the time (109 of 122), with only some 0.29 (27 of 92), and with none it abstains 0.86 (32 of 37). Exploratory, not adopted: top 10 shown (batched) cut answerable abstains from 44 to 28 and gold-in-context rose 0.85 to 0.89, but trap abstain fell to 0.815 and the faithfulness rule was not met (Run 15).

## Results at a glance (dev split; details and caveats in the run log)

| # | Question | Result |
|---|---|---|
| 1 | Does clause-aware chunking beat naive RAG? (285 dev questions with gold, Run 11) | Clause chunks + breadcrumb + hybrid + rerank: hit@1 0.61, hit@5 0.83, MRR 0.70. Best raw-PDF baseline (fixed 512-token windows): 0.41 / 0.76 / 0.56. Paired gain in hit@1 +0.20 (95% range +0.13 to +0.26). |
| 2 | Does a looser abstain rule (prompt v2) help a small model? (Run 12) | It cut false abstains (0.23 to 0.16, gold context) but of 40 questions it newly answered only 4 were judged correct and 18 wrong. **Not adopted.** |
| 3 | Does a stronger answer model help? (Run 13, `gemini-helium`, v1 prompt) | False abstain with the gold chunk shown 0.23 to 0.04. On a fixed 60-question sample judged correct 0.70 vs 0.40, with the same 4 wrong answers of 60 for both models. Full dev set judged on the real pipeline: 0.67 of the 204 answers given are correct (0.55 of all 251 answerable questions, 0.71 counting partial), 12% wrong, faithful 0.93. Cross-clause (0.25) and comparison (0.33) questions are weakest. About 15 s per answer, billed key. |
| 4 | Does it refuse when the policy does not say? | Strict abstain on trap questions 0.85 (flash-lite 0.96). The 7 extra answered traps were read by hand: all said "not covered" and added only accurate, relevant clauses (53 of 54 acceptable; post hoc, one unread). |
| 5 | Can the judge be trusted? | Calibrated on 30 hand labels: agreement 0.87 (correctness) and 0.93 (faithfulness), kappa 0.44 / 0.47, all negative controls passed. Known to be strict about completeness. |
| 6 | Does a prompt that says "answer the supported part, name the gap" fix the refusals on partly answerable questions? (Run 14, prompt v3, helium) | Partial questions judged good 0.26 to 0.44 (flat abstain 0.68 to 0.50), and all 9 newly answered trap questions were read by hand as acceptable. But of 28 answerable questions it newly answered, only 2 were correct and 19 wrong (0 of 16 correct when the gold chunk was not in the context), and faithfulness fell to 0.81. **Not adopted; v1 stays.** The refusals it removed were mostly the questions the model could not do. |

## Three findings

1. **Structure beats size.** Clause-level chunks with a breadcrumb beat fixed windows by +0.20 hit@1, while raw PDF text and fixed
   windows score the same. The gain comes from the clause structure, not from text cleaning.
2. **Loosening the abstain rule moves errors, a stronger model removes them.** Prompt v2 on the small model turned abstentions into
   mostly incomplete or wrong answers. The stronger model with the original prompt answered almost everything it should, without
   adding wrong answers on the sample. Fix the model before touching the abstain rule.
3. **A prompt cannot create missing evidence.** Telling the model to answer the supported part turned abstentions into mostly wrong answers on answerable questions, because in more than half of those the right clause was never retrieved. The model's abstain under v1 was informative: it marks the hard questions. Fix retrieval and context first; use the abstain as an escalation signal.
4. **Every single metric has a blind spot.** The abstain rate counts "not covered, but here is the related clause" as a failure;
   the number check cannot see a wrong figure that exists elsewhere in the excerpt; the judge is strict on completeness. Results
   are reported with several lenses and a hand-read sample.

## Limitations

- Two insurers, one document each. No claim about a third insurer until one is tested.
- Dev numbers only; the test split is for a single final run with a frozen configuration.
- The golden set is author-labelled (352 of 467 questions are public forum questions that the author checked by hand); one
  question moves the full dev score by about 0.3 points, and a slice by much more.
- One judge model, one 60-question judged comparison, no second judge yet; hand-read samples are small.
- The stronger model costs money and about 15 s per answer; no caching, serving layer or PII handling yet.
- Partly answerable questions are still the weakest group: helium refuses outright on 0.53 (gold context) to 0.68 (real pipeline). When it does answer, 0.82-0.88 are judged good by the partial-aware judge (calibrated on labels that were all one class, so its two weaker verdicts are checked by controls only). A prompt that tells the model to answer the covered part (v3, Run 14) was tried and not adopted.
- Not production-ready as an autonomous answerer: about one answer in eight is wrong and one in fourteen is not faithful to its citations. It is a measured baseline; see the "Journey" table for the cascade, risk-coverage and human-escalation steps.

## What exists today

| Stage | State |
|---|---|
| Layout-aware PDF ingestion (two structurally different insurers) | Done |
| Golden set v7: 467 questions, all human-checked, 339 dev / 128 test, trap and partial types | Done, frozen (`src/eval/freeze_golden.py`) |
| Retrieval harness: BM25, dense (BGE-M3), hybrid (RRF), reranker, strict metrics, bootstrap ranges and paired tests | Done |
| Raw-PDF baseline | Done (Run 10) |
| Hinglish query rewrite | Tested, not shipped (Run 7) |
| Answer generation with citations and abstention (two prompts, two models) | Done on dev (Runs 8, 11, 12, 13) |
| Number-grounding check | Done, used as a read-this flag |
| LLM judge calibrated on hand labels | Done; second judge from another vendor not yet |
| Partial-aware judge (`judge_partial.py`) | Done; calibration labels all one class, flash-lite sheet still to label |
| All prompts in one file (`src/prompts.py`), ids pinned by a test | Done |
| Test-split run, adversarial suite, FastAPI / pgvector / demo UI | Not started (see "Journey") |

## Data

| doc_id | Document | Layout |
|---|---|---|
| `nb-reassure30-pw` | Niva Bupa ReAssure 3.0 policy wording | Hierarchical numbering (`2.1.33`, `5.1.2`), tables, side panels |
| `icici-chi-pw` | ICICI Lombard Complete Health Insurance policy wording | Two columns, lettered/roman outline (`e.i.5.iii`), bold headings, tables |

Sources and UINs are listed in `data/raw/sources.csv`. PDFs are not committed.

## Ingestion (`src/ingest/`)

PDF text is not a stream of paragraphs: clauses are numbered in different styles, tables break across pages and wrap
cells, and side panels repeat the text in simpler words. The splitter turns each PDF into **clause-level chunks** that
keep their number, title, section path, page range and (for exclusions) the exclusion code.

- **Numbered mode** (Niva Bupa): hierarchical clause numbers, validated for sequence so a stray number in a sentence
  is not mistaken for a heading.
- **Outline mode** (ICICI): numbering alone cannot separate a heading from a list item, so each line carries
  typesetting (bold, marker bold, indent step) and headings are decided from that. Chosen automatically when numbered
  mode finds too few clauses.
- **Tables**: extracted with PyMuPDF, headers resolved, split and wrapped rows repaired, each table given a title and
  its owning clause.
- **Side panels** ("Simplified for you") become separate non-authoritative chunks.
- **Boilerplate** (running headers/footers) is detected by repetition and removed.

Result: Niva Bupa 179 clauses -> 238 chunks; ICICI 147 clauses -> 194 chunks; 0 pages without a chunk; 18/18 ICICI and
16/18 Niva exclusion codes found (Excl07 and Excl14 do not exist in that policy).
Rules are structural, not tuned to one PDF; generalisation to a third insurer is **not** claimed until tested.

Each chunk record carries `chunk_id`, `doc_id`, `clause_number`, `clause_title`, `section_path`, `page_start/end`,
`chunk_type` (clause / table / simplified_panel), `text` and `embed_text` (the text with a one-line breadcrumb:
`ReAssure 3.0 (Niva Bupa) | 6 General Terms > 6.1 ... > 6.1.1 Free Look Period`).

## Golden set (`data/eval/`)

**Current version (v7, frozen): 467 questions**, all `verified_by_human` (the 352 forum questions were checked one by one by the
author), 339 dev and 128 test. Types: lookup 159, cross_clause 66, no_answer 71, table 47, partial 48, comparison 41,
definition 35. Authors: claude_draft 45, gemini_draft 55, user_draft 15, forum_draft 352. The `partial` type marks questions
the wording only partly answers; the reference starts with "Partial." and says what the model must state is missing.
Procedure and audits: [docs/RUNLOG.md](docs/RUNLOG.md) ("Golden set v6 (frozen)", "v7", "The partial type", "v5 audit"). The
rest of this section describes how the first 115 questions were built and is kept for the record.

### How the first 115 questions were built (v4)

115 questions with gold chunk id(s), a short reference answer, and tags (type, language, difficulty, author,
insurer). Every row was **verified by the project author against the PDFs** (`verified_by_human`).

**How it was built (four rounds)**
1. **q001-q045**: short, clean questions drafted by an AI assistant from the real chunk text, phrased as a customer
   would, not in the policy's wording.
2. **q046-q115**: 70 harder questions (71 were drafted; q116, a weaker duplicate of q061, was removed) in the style real users type: typos (`preium`, `hosptal`, `wating`), punctuation
   noise (`??`, `..`), Hindi/English code-mixing, colloquial Hindi (`motiyabind`, `kaan ka mail`, `kutta kaat liya`),
   long multi-part questions. 55 were AI-drafted from chunk text, 16 written by the author.
3. **De-leaking pass**: the first version of round 2 quoted marketing feature names that BM25 could match literally
   (e.g. "lock the clock", "flight mode"). 20 questions were rewritten into plain descriptions ("entry age freeze wale
   benefit", "i paused my policy before going dubai trip"). Gold chunks, answers and splits were untouched. Check: gold
   clause titles appearing verbatim in a round-2 question fell from 5 of 71 to 1 of 71.
4. **Style alignment**: the first 45 questions were short and clean (about 10 content words, 20% Hinglish) while the
   later 71 were long and noisy (about 19 words, 48% Hinglish), so any score mixed question style with retrieval
   quality. The first 45 were reworded into the same style: situation context, typos and `??` noise, code-mixing.
   Result: 16.7 vs 19.0 content words, 47% vs 48% Hinglish. **Only wording changed**: gold chunks, reference answers,
   types, difficulty and splits are identical (checked by script). Original wording is kept in `question_v0`, a
   side-by-side review file is `data/eval/rewrite_review_q001_q045.csv`, and `wording_checked` is `true` for all 45
   (the author re-read each new wording). Facts that exist in both policies (grace period, free look, ...) keep a loose
   insurer cue ("niva", "icici lombard"); without one the question would be ambiguous between the two policies and
   the single gold chunk would be unfair. The previous version is archived in `data/eval/archive/`.

**What is in it**

| Type | Count | | Language | Count | | Author | Count |
|---|---|---|---|---|---|---|---|
| lookup | 56 | | English | 60 | | claude_draft | 45 |
| table | 19 | | Hinglish | 55 | | gemini_draft | 55 |
| cross-clause | 11 | | | | | user_draft | 15 |
| comparison | 11 | | | | | | |
| definition | 8 | | | | | | |
| no-answer | 10 | | | | | | |

- 49 of 115 questions need **two or more** gold chunks (cross-clause and comparison questions, plus multi-clause
  lookups). 80% of the round-2 questions name no insurer (they are about features that exist in only one policy);
  93% of the first 45 name one (they ask about facts both policies have).
- `author` records who drafted the wording (`claude_draft`, `gemini_draft`, `user_draft`); the first 45 were drafted by
  Claude and later reworded to the common style.
- **Trap questions** (no-answer, 10): a placeholder in the wording (`Rs. xxx` per day), a false premise (maternity
  waiting period in a policy that excludes maternity), a dynamic lookup (is this hospital in the network), an
  out-of-corpus topic (tax benefit under 80D), absent-from-wording items (claim settlement ratio, COVID), and a
  near-miss where the wording says "as per the Policy Schedule" with no number. They have no gold chunk; they are
  scored later on abstention, not on retrieval.
- **Dev / test split:** 84 dev (77 with gold chunks), 31 test (28 with gold). Tuning uses dev only; the test split is
  untouched until final numbers.
- Human verification caught real errors: e.g. two reference answers had drifted from "60 months" to "6 months" for the
  moratorium period; both policies say sixty continuous months.

**Known issues / open items**
- Done: the four stray-script words (q057, q069, q075, q080) are fixed and `wording_checked` is `true` for q001-q045 in
  the repo copy (synced from the author's CSV; BM25 rows on the synced file reproduce the author's numbers exactly).
  q036 (LASIK) and q045 (COVID) are no-answer questions and were kept deliberately vague about power/treatment so they
  stay unanswerable.
- Done: q116 (a weaker copy of q061 that dropped the "airline SMS came 8 hours before departure" detail) was removed.
  The previous file is archived as `data/eval/archive/golden_set_v4_with_q116_and_stray_words.csv`.
- Reference answers still use marketing feature names (that is fine for answers, not for queries).
- 115 is still small: one question moves a dev score by about 1.3 points. Target is 150-200.

## Metrics

**Used**
- **hit@k**: share of questions where *any* gold chunk is in the top k (k = 1, 3, 5, 10). Lenient for multi-chunk
  questions.
- **full@k**: share of questions where *all* gold chunks are in the top k. The strict number; judge cross-clause and
  comparison questions on this, not on hit@k.
- **recall@5**: average fraction of a question's gold chunks found in the top 5.
- **MRR**: mean of 1 / rank of the first gold chunk (rank 1 -> 1.0, rank 4 -> 0.25, not found -> 0).
- **tok@5**: average size of the top-5 chunks, i.e. how much context the answer model must read per query.
- **ms/q**: mean wall time of one retrieval call, after a warm-up and with no result caching.
- **pool ceiling** (reranker runs): a reranker does not search, it only re-orders the N candidates the first stage
  (hybrid) hands it. If a gold chunk is not among those N, no reranker can bring it back. The ceiling is the share of
  questions whose gold chunk is inside the pool, printed in two strengths: **any-gold** (at least one gold chunk is in
  the pool; the ceiling for hit@k) and **all-gold** (every gold chunk is in the pool; the ceiling for full@k). Example:
  a question needs clauses A and B; the hybrid top-20 holds A but not B -> counted for any-gold, not for all-gold.
  Reading it: ceiling about 1.00 means a bigger pool buys nothing; a low ceiling means fix the first stage, not the
  reranker.
- Reported per slice (type, language, author, one vs several gold chunks), not as one overall number.

**Planned for later stages:** faithfulness, answer correctness (LLM judge calibrated against hand labels), citation
accuracy, abstention quality (refusing no-answer questions without refusing answerable ones), latency and cost.

**Deliberately not used:** precision@k (capped when there are only 1-2 gold chunks), BLEU/ROUGE, uncalibrated
RAGAS-style scores, and a single overall accuracy.

## Retrieval methods compared

| Method | What it does |
|---|---|
| **BM25** | Keyword search: counts query words in each chunk, rare words weigh more. No sense of meaning. |
| **Dense** (BGE-M3) | Turns the question and every chunk into vectors; nearest by cosine similarity. Handles paraphrase and Hinglish. |
| **Hybrid (RRF)** | Runs BM25 and dense, then fuses ranks: `score = sum 1/(60 + rank)` over both lists. |
| **`(ctx)`** | The embedding model sees `embed_text` (breadcrumb + clause) instead of the bare clause. BM25 always uses bare text. |
| **`+scope`** | If the question names exactly one insurer, search only that document and drop the brand words from the query. Both or neither named: search everything. |
| **`+rerank N`** | Two-stage funnel. Hybrid retrieves a pool of N candidates; a cross-encoder (`bge-reranker-v2-m3`) reads question and chunk *together* and re-sorts them; the top k are kept. |
| **`fixed512`** | Baseline chunking: the same text cut into 512-token windows, 10% overlap, ignoring clause structure. |

`--rerank 20` vs `--rerank 50` is the pool size: how many hybrid candidates the reranker sees. Larger pools raise the
ceiling (more chances the gold chunk is inside) but cost roughly proportionally more latency and GPU memory. The
harness prints the pool ceiling so the trade-off is measured, not guessed.

## API keys: one key per run, no rotation

An earlier version switched to a second or third Gemini key when the first hit a rate limit (HTTP 429). That was removed: rotating keys
across projects to get past a quota for one application is quota circumvention under Google's API terms and can get projects flagged or
suspended. Now a run uses exactly one key (`GEMINI_API_KEY`, or the variable named with `--key-env`), prints its last 5 characters
(`using GEMINI_API_KEY …CL1cA`), saves that tail in each answer line, and on a 429 waits 60 s and retries the SAME key, up to 4 tries; then it
stops with a resume message (answers so far are saved, the same command continues). Keys are never written to files or printed in full.
Ways to get more throughput that are within the terms: pace requests under the per-minute limit (`--pause`), spread a run over several days,
use another provider with its own account and quota (Groq for the judge), or enable billing on one project for higher limits.

## Techniques considered: what we use, what we skip, and why

"Measured" means one of our own ablation rows (Run numbers refer to [docs/RUNLOG.md](docs/RUNLOG.md)); "reasoning" means it has not been tested here, so treat it as a plan, not a finding.

| Technique | Status | Evidence | Why / why not |
|---|---|---|---|
| Metadata filtering (insurer, plan, doc type) | Tested; serving only | Measured (`+scope`) | Helped BM25 clearly, not established for dense, hybrid or rerank (the reranker already separates insurers). In the product the filter should come from the user's chosen policy, not from guessing the brand in the question. Use at serving time; comparison questions need one search per insurer. |
| HyDE (embed an LLM-written hypothetical answer) | Not used | Reasoning, plus the rewrite result | Same shape as the query rewrite we tested (extra LLM call, +2.3 s): no clear gain on the shipped pipeline. HyDE adds a risk the rewrite lacks: an invented number ("15 days") steers search toward the wrong clause. Revisit only if a first-stage miss pattern appears. |
| Agentic RAG (LLM plans, calls tools, loops) | Not used | Reasoning | The weak spots are comparison and cross-clause questions (0.75 correct on 8 each). A fixed plan "search each insurer separately, then merge" is cheaper, deterministic and testable. An agent loop adds latency and variance and cannot be evaluated on 16 questions. Revisit if the fixed plan is not enough. |
| Prompt-injection guard | Partly used; extend at serving | Reasoning | Used: the prompt tells the model excerpts are data and not instructions, and citations are validated by code. The documents are public wordings we ingest, so poisoned documents are low risk. To add: a handful of adversarial test questions (ignore your rules, off-topic) scored like trap questions, and an input length limit. Classifier guards (Llama Guard type) are not needed for a demo. |
| PII protection | To add at serving | Reasoning | People paste policy numbers, phone, PAN or Aadhaar. Cheap and testable: regex masking before the LLM call and before logs. We store no user data, and no PhonePe data is used. |
| Caching: embeddings | Used | Measured (runs are fast after the first) | Key = hash of model + text. |
| Caching: exact answer cache | To add at serving | Reasoning | Key = normalised question + context hash + prompt id + model. Safe, saves cost on repeated demo questions. |
| Caching: semantic answer cache | Not used | Reasoning | Questions that differ in one fact ("monthly" vs "annual", Niva vs ICICI) look nearly identical to an embedding but have different answers; one false hit gives a wrong policy fact. It needs a tuned threshold and its own evaluation, for little gain at demo traffic. |
| Model routing (cheap vs strong model) | Not used yet; planned as an offline simulation first (Journey, cost autopilot) | Reasoning | Run 13 gives the data: on the same 60 questions flash-lite is correct 0.40 and helium 0.70 with equal wrong counts, and flash-lite abstains on 17 where helium answers 15. So a cascade "cheap model first, escalate on abstain or on a grounding flag" can be simulated without new calls. Traps must still abstain after escalation: measure that. A router is kept only if it matches the strong model's accuracy at lower cost. |
| Observability (traces, cost, latency) | To add at serving | Reasoning | Offline we already save per-question metrics. For serving: one structured log line per request (masked question, retrieved chunk ids and scores, stage timings, tokens, model, prompt id, abstain, citations) into a Postgres table, plus a thumbs up/down column. A hosted tracer (Langfuse, LangSmith, Phoenix) is optional later; their current features have not been checked, so compare them from their docs first. |
| Freshness score | Not as a number | Reasoning | What matters is the document version: ReAssure 2.0 vs 3.0, UIN, date. Show version and date in each citation and never mix versions in one answer. A numeric freshness score would be invented. |
| Trust score | As a documented tier, not a number | Reasoning | `authoritative` and `host_type` (regulator vs third-party mirror) already exist as metadata. Show them; keep regulation, policy wording and CIS distinct. |
| Retrieval confidence / consistency | Log now, analyse later | Reasoning | Save the reranker top-1 score and margin, whether BM25 and dense agree, and whether the cited chunk is rank 1. Then check how well they predict a wrong answer using the judge's grades (65 correct vs 12 not). Ship a confidence signal only if it predicts errors. |
| Number-grounding check | Candidate | Reasoning | Every number in an answer must appear in the cited excerpts, else flag it. Deterministic and cheap, and would have caught q066 ("Noida Zone 6") without an LLM. |
| Context expansion (merge sibling parts `#1`, `#2`) | Candidate | Run 9 hints | "Cited all gold chunks" is 0.75 largely because clauses are split into parts. Giving the model the whole clause when one part is retrieved is cheap and targets a known failure. |
| Raw-PDF baseline | Built | Pending run | See above. |
| Long-context baseline (put the whole policy in the prompt) | Optional experiment | Reasoning | The honest strongest alternative for single-document questions. RAG wins on cost, latency, citations and multi-document search. Costs about 5M tokens for 84 questions, so only if free-tier limits allow. |
| Fine-tuning embeddings or the reranker | Not used | Reasoning | 115 questions are too few to train on without overfitting, and hit@5 is already 0.99. |
| BGE-M3 sparse / ColBERT output, SPLADE | Not used | Reasoning | Retrieval has almost no headroom left (hit@5 0.99). |
| LLM-written chunk context (contextual retrieval) | Not used | Measured, indirectly | Our free breadcrumb context (`(ctx)`) already gave the gain (hit@1 +0.14). |
| Multi-turn memory ("and for ICICI?") | Not in scope | Reasoning | v1 is single-turn. A follow-up needs query rewriting from history, which is its own evaluation. |
| Smaller or faster reranker | Worth a row | Measured latency | rerank20 costs 3 to 8 s a query on the laptop. Pool 10, or a smaller reranker, would be a latency row with its quality cost beside it. |

**Skip list, short:** semantic answer cache, agent loop, HyDE, classifier guards, embedding/reranker fine-tuning, sparse/ColBERT,
LLM chunk contexts, numeric freshness/trust scores. Each is either already covered by a measured result, has no headroom to
improve, or adds risk and cost that the 84-question dev set cannot measure.

## Tool choices: what we use, what we do not, and why

**Why plain Python and not LangChain / LlamaIndex.** What a framework gives you: provider adapters, prompt templates,
retriever and chain interfaces, output parsers, connectors to many vector stores and file types, and tracing. What we would
build anyway: one HTTP call per provider (about 15 lines each), one prompt string, one JSON parser. What the framework would
add: layers between us and the exact text sent to the model, which this project needs to control, version and replay.

| | Plain Python (chosen) | LangChain | LlamaIndex | Haystack |
|---|---|---|---|---|
| Main strength | Total control, every line explainable | Largest ecosystem of connectors, agents, tracing (LangSmith) | Strong ingestion/index abstractions for documents | Clean pipeline objects, production-minded |
| Fit to our retrieval | Our BM25, RRF, phased GPU memory, per-question timing and caching are custom; they plug in as-is | We would write adapters wrapping our custom retrievers, then call them through its interface | Same: its indexes would replace parts we already evaluated row by row | Same |
| Control of the prompt text | Exact, hashed (`PROMPT_ID`), saved with every run | Templates and message objects sit between you and the final string | Same | Same |
| API churn | Ours | High (package splits and renamed classes are common) | Medium | Lower |
| Cost for us | We write ~100 lines of glue | Learn its objects, debug through them | Same | Same |
| Right when | The point is to measure and understand each component | Fast prototype, many data sources, agents with tools | Quick RAG over a pile of documents | A team wants a maintained pipeline framework |

Honest limit of this choice: in many companies the framework is what you inherit, so being able to read LangChain code
matters for interviews. We choose plain Python because every component here must be justified by an ablation row, which
needs full control over inputs; we are not claiming frameworks are bad. If the project later needs agents or many connectors,
revisit.

**Orchestration, tracing and gateway: not adopted yet; what we will pick when, and why.**

| Tool | What it is good at | Fit to this project | Decision |
|---|---|---|---|
| LangGraph | Stateful agent flows: loops, branches, human-in-the-loop, retries as a graph | Today the pipeline is a straight line. It gets branches once there is a router, a cascade and a gate (route -> answer -> gate -> escalate -> human) | Not yet. A plain function with `if` is enough for the offline simulation; revisit when the flow has three or more branches. A reasonable thing to use in the serving demo |
| LangChain | Connectors, chains, agents (see above) | Hides the exact prompt and inputs we must control | Not used |
| Langfuse | Open source, self-hostable tracing: per-request traces, tokens, cost, latency, prompt versions, datasets | This is the observability we need in the serving layer; our JSONL files do the same job for offline experiments | Planned for the serving layer (public data only, so a hosted free tier is acceptable) |
| LangSmith | The same idea as Langfuse, hosted by the LangChain team, strongest with LangChain | We do not use LangChain; closed and paid beyond a free tier | Not planned |
| Gateway (LiteLLM-style proxy, or our own ~150 lines) | One call interface, retries, rate limits, fallback to another model, routing, per-call cost logs | Needed once there is more than one model tier | Write a small one ourselves first (explainable, testable with fakes), name LiteLLM as the off-the-shelf option |

Fallback to another *model or provider* is fine. What this project does not do is rotate keys across several accounts to multiply a free quota (see "API keys").

**Rule for the rest of the project:** every new tool, framework or architecture gets this kind of comparison here before
we adopt it: the options, what each is good at, and why we pick one.

## Stack

Python, PyMuPDF (layout + tables), a small pure-Python BM25 (no external search dependency), BGE-M3 via
sentence-transformers (dense embeddings, cosine), reciprocal rank fusion (k0 = 60, depth 50), `bge-reranker-v2-m3`
cross-encoder.
Planned: Postgres + pgvector, FastAPI, Gemini embeddings as a comparison row, a different judge LLM with pinned model
names. Why plain Python and not a framework: see "Tool choices" above.

## Repo layout

```
data/raw/sources.csv            source documents, UINs, URLs (PDFs not committed)
data/eval/golden_set.*          467 questions (CSV for review, JSONL for code; frozen by freeze_golden.py)
data/eval/archive/              earlier versions of the golden set
docs/RUNLOG.md                  the lab notebook: every run, method write-ups, audits
src/prompts.py                  every prompt sent to a model (answer v1/v2, query rewrite, two judges), with ids and status
src/ingest/                     clause_splitter.py, layout.py, tables.py, peek_*.py (diagnostics)
src/eval/retrieval_eval.py      retrieval ablation harness (BM25, dense, hybrid, scope, rerank, raw-PDF baseline)
src/eval/compare_rows.py        bootstrap ranges and paired row-vs-row comparison
src/eval/rewrite_queries.py     LLM query rewrite (tested, not shipped)
src/eval/audit_golden.py        mechanical audit of the golden set
src/eval/freeze_golden.py       CSV -> frozen JSONL with a checksum
src/rag/build_contexts.py       runs the chosen retrieval pipeline once and saves the top-5 chunks per question
src/rag/generate_answers.py     answer + citations + abstention from saved contexts (prompts v1/v2), deterministic checks
src/rag/grounding.py            number-grounding check; check_grounding.py and show_grounding_case.py run and inspect it
src/rag/judge_answers.py        LLM judge with calibration, negative controls and --ids sampling
src/rag/judge_partial.py        judge for partly answerable questions (good / gap_not_named / wrong), with its own controls
src/rag/read_cases.py           read chosen questions by hand: both models' answers, judge grades, cited excerpts
src/rag/make_label_sheet.py     hand-label sheet for judge calibration
src/rag/flip_analysis.py        which questions changed between two answer files
src/rag/make_flip_sample.py     sample lists and CSVs to read by hand after a change
src/rag/make_model_sample.py    fixed stratified sample for comparing answer models
src/rag/summarise_flip_judge.py judged results split by group; compare_judged.py is the paired comparison
src/rag/sync_types.py           copy question types into saved contexts without re-running retrieval
tests/                          unit tests (ingestion, retrieval, generation, judge, grounding, helpers)
results/                        ablation tables and per-question misses
```

## Reproduce

```bash
pip install pymupdf sentence-transformers numpy torch pytest
python src/ingest/clause_splitter.py <pdf> ...        # see --help; writes data/processed/*.chunks.jsonl
python src/eval/retrieval_eval.py \
  --chunks data/processed/nb-reassure30-pw.chunks.jsonl data/processed/icici-chi-pw.chunks.jsonl \
  --golden data/eval/golden_set.jsonl --split dev --verified-only \
  --retrievers bm25 dense hybrid --scope --rerank 20 50 \
  --embed-field embed_text --sets clause \
  --out results/ablation_dev_v5_ctx.csv --misses results/misses_dev_v5_ctx.jsonl \
  --per-question results/perq_dev_v5_ctx.jsonl
python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl --baseline "clause(ctx)+hybrid"
```
Expect `retrieval_eval r9-2026-12-11 ...` as the first line of output. Use `--embed-field text` for the non-contextual clause rows. The first dense run downloads BGE-M3 (~2 GB) and caches
document embeddings under `.cache/` (query embeddings are never cached, so latency numbers are honest). Run `pytest`
for the unit tests.

**One command runs every row.** The harness runs in phases so the two large models are never on the GPU together:
1. Build every retriever; chunk embeddings come from the disk cache after the first run.
2. Embed each question once (plus its brand-stripped version for `+scope`), timing each embedding. Later rows replay
   the stored vector and add the stored time to their latency, so `ms/q` stays honest.
3. Run all BM25, dense, hybrid and `+scope` rows, then print the pool ceiling.
4. **Unload BGE-M3 and free the GPU cache**, then load the reranker and run the `+rerank` rows.

**Memory safety (Apple silicon).** A first attempt ran out of GPU memory (MPS) when BGE-M3 and the reranker were loaded
together. Now: the reranker uses 512-token pairs and batches of 4; GPU cache is released after every call; each row
prints GPU memory (`[gpu x.x GiB]`); on an out-of-memory error the reranker automatically halves its batch size and, at
batch 1, finishes on the CPU (the run says so, because `ms/q` then mixes devices); and the run stops if any embedding
or score is NaN/inf instead of printing a wrong table. If memory is still tight, add `--embed-device cpu` (BGE-M3 only
embeds short questions at query time) or `--rerank-device cpu`, and quit memory-heavy apps first. Do not set
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`: it removes the safety limit and can freeze the machine.

**Check you are running the current file.** The first line of output must read `retrieval_eval r8-...`. An older copy
of the script (no version line) lacks the memory fixes and will crash the same way.

## Method notes (what each choice means and why)

- **Why RRF with k0 = 60?** Reciprocal rank fusion scores a chunk as the sum over retrievers of 1 / (k0 + rank). k0 damps the
  influence of the very top ranks, so one retriever's number 1 cannot outvote everything else. 60 is the value from the
  original RRF paper (Cormack, Clarke, Buettcher, 2009). It was **not tuned here**; a sensitivity row (k0 = 10 / 60 / 100) is
  planned to show the results do not hinge on it.
- **How do the confidence ranges work?** Questions are resampled with replacement 10,000 times, the metric is recomputed on each
  resample, and the 2.5th and 97.5th percentiles are the 95% range. For two rows the *same* resampled questions are used for both and
  the difference is taken per resample (paired), which is much tighter than comparing two separate ranges. An exact sign test on
  the questions where the rows differ gives a p-value without any resampling.
- **Why was kappa low (0.44) when agreement was 0.87?** Kappa subtracts the agreement expected by chance: (observed - chance) /
  (1 - chance). The 30 hand labels were 29 "correct" and 1 "partial", so two raters would agree about 77% of the time by chance
  alone, and 0.87 against that baseline is only moderate. That is why the judge also had to pass negative controls (swapped answers,
  changed numbers, unsupported claims), which need no human label.
- **Why a separate judge model?** A model tends to grade its own style kindly, so the judge must differ from the answer model
  (the code refuses to run otherwise); a second judge from another vendor is planned.
- **Why is the abstain rate not the whole story?** It counts any non-abstaining reply as an answer. A reply that says "the text
  does not cover this" and then adds related clauses is closer to the right behaviour than to a failure, so trap results are
  also read by hand and a "names the gap" class is planned.
- **Whiteboard test.** For every component (clause splitter, RRF, reranker, grounding check, bootstrap, kappa) the owner should
  be able to rebuild it from the description above without the code.

## Journey: what we did, why, result and status

Chronological. Details and caveats for every row are in [docs/RUNLOG.md](docs/RUNLOG.md). "-" means no result yet.

| # | Concept covered or next | Why we did it | Result | Status |
|---|---|---|---|---|
| 1 | Scope and rules: public data only (IRDAI regulations, two insurers' wordings), tune on dev only, every component needs an ablation row | Nothing confidential can be used, and a result is only believable if the test split stays untouched | Scope fixed to Niva Bupa ReAssure 3.0 and ICICI Lombard Complete Health; no claim of generalising beyond them | Done |
| 2 | Layout-aware PDF ingestion and clause splitter (breadcrumbs, tables, split clauses) | Fixed windows cut clauses and tables in half; the answer to a policy question lives in one clause | Clause chunks with a breadcrumb for two structurally different insurers; structural rules, not tuned per document | Done |
| 3 | Golden set v4 to v7: 467 questions (352 real forum questions), English and Hinglish, types incl. no_answer and partial, 339 dev / 128 test | You cannot improve what you cannot measure; traps and partial questions test refusing and partial answering | All 467 rows human-checked and frozen with a checksum; test split untouched | Done (frozen) |
| 4 | Retrieval metrics and statistics: hit@k, full@k, MRR, paired bootstrap, exact sign test | One question moves a score by 0.3 points; differences must be tested, not eyeballed | Every comparison reports a 95% range and a paired test | Done |
| 5 | Retrieval ablations: BM25, dense (BGE-M3), RRF hybrid, cross-encoder rerank, insurer scope, raw-PDF baseline (Runs 1-11) | Show which component earns its place instead of assuming it | Clause chunks + breadcrumb + hybrid + rerank: hit@1 0.61, hit@5 0.83, MRR 0.70; +0.20 hit@1 over fixed windows; the gain comes from clause structure, not text cleaning | Done |
| 6 | Hinglish query rewrite with an LLM (Run 7) | Informal and mixed-language questions might retrieve better in plain English | No gain over the plain question | Done, not shipped |
| 7 | Answer generation: saved contexts, numbered excerpts, JSON with citations and abstain, gold-context oracle condition | Separate retrieval errors from answer errors; make runs repeatable | Answers cite real excerpts; with the right clause shown, a strong model abstains falsely only 4% of the time | Done |
| 8 | Number-grounding check (every figure must appear in the cited excerpts) | Invented numbers are the most damaging error in insurance | 12 of 258 helium answers flagged, all benign after reading; a read-this flag, not yet a gate | Done |
| 9 | LLM judge calibrated on 30 hand labels, negative controls, separate judge model | Free-text answers need a grader, and the grader must be tested | Agreement 0.87 (correct) and 0.93 (faithful), kappa 0.44 / 0.47; strict about completeness; noisy on some questions (q131) | Done |
| 10 | Prompt v2 on a small model (Run 12) | Many abstentions looked like needless refusals | False abstain fell, but most new answers were incomplete or wrong; repeat runs showed model drift | Done, not adopted |
| 11 | Stronger answer model (Run 13, gemini-helium) and full dev judging | Fix the model before touching the abstain rule | Judged correct 0.70 vs 0.40 on a 60-question sample; real pipeline: 0.67 of answers given correct, 0.55 of all answerable questions, faithful 0.93; weakest: cross-clause 0.25, comparison 0.33 | Done |
| 12 | Partial-aware judge with controls (Run 13) | The first judge scores 'give the covered part and name the gap' as incomplete | Judge accepted by rules set in advance; helium good 0.26 of all partial questions (real pipeline), refusing outright on 0.68; labels were all one class, so two verdicts rest on controls | Done |
| 13 | Prompt v3: answer the supported part, name the gap (Run 14) | Cut the refusals on partly answerable questions | Partial good 0.26 to 0.44 and traps stay safe (9 of 9 read as acceptable), but 19 of 28 newly answered answerable questions were wrong; prompts cannot supply missing evidence | Done, not adopted |
| 14 | All prompts in one file with ids pinned by a test | A prompt is part of the experiment; results must name the wording that produced them | `src/prompts.py`, five prompts, ids unchanged | Done |
| 15 | Retrieval miss analysis: where gold chunks are lost (bm25 / dense / fusion / pool / reranker), who loses, what expansion would recover | About 32 of 47 false abstains had no gold chunk shown; cross-clause full@5 is low | Questions with all gold chunks present: top-200 of a retriever 270/285, fused top 50 191, rerank pool 161, top 5 131 (0.46); any gold in top 5 0.83. Questions with one gold chunk: full@5 0.89; with 2+ (203 of 285): 0.29. The five-chunk limit and the fusion depth, not split clauses, are the main losses | Done |
| 16 | Context expansion (bring split-clause parts and sibling clauses with each hit) | 28% of chunks are split-clause parts | Measured before building: full coverage 0.46 to 0.48 (split parts) and 0.49 (siblings) for about 625-739 extra words per question. Not built | Done, not built |
| 17 | More chunks in the context: top 10 instead of top 5 (Run 15, pre-registered) | Most questions need 2+ gold chunks and five slots cannot hold them | Batched top 10 vs batched top 5: 16 false abstains became answers, none lost, 13 of 16 judged correct or partial; traps 0.85 -> 0.81, all 4 new trap answers read as fine; faithful 0.878 on the registered check (misses 0.90), but all 5 flags were judge errors on hand-read | Done: not adopted by the registered rules; top 5 stays default; top 10 is the leading candidate (needs one unbatched confirmation) |
| 18 | Batching several questions per call to fit a free-tier request limit (Run 16, pre-registered experiment) | 20 requests a day on the free helium key cannot finish a 339-question run | Batch size 10: 324/339 decisions same as one per call (95.6%), traps 0.85 both, 60-sample correct 26 vs 24, 0 invalid replies or bad citations; all 5 pre-registered rules pass | Done: accepted for exploratory dev runs only |
| 19 | Retrieval sensitivity and per-insurer retrieval: RRF k0 and pool size rows; search each insurer for comparison questions that name none | Check that the untuned defaults are not hiding a gain | - | Partly done (dev): pool/depth sweep +3-4 points on full@10 (needed +5); Cohere rerank-v3.5 on the same pool full@10 0.602 to 0.610, gained 14 lost 12 (not a candidate). Nothing adopted. k0 and per-insurer scope still open |
| 20 | Judge trust: label flash-lite partial answers, a 'names the gap' class for traps, a second judge from another vendor with inter-judge kappa | One judge is a single point of failure and graded the same fact two ways | Second judge Qwen 3.8 27B (Cerebras), same prompt and labels: controls pass, faithfulness 0.93 passes, correctness agreement 0.73 fails (kappa 0.19; always stricter about omissions), so not accepted as a drop-in; used as a sensitivity check. Still to do: inter-judge kappa, read q056/q105, flash-lite partial labels, 'names the gap' class. Inter-judge on 41 top-10 answers: correct-vs-not agreement 0.88 (kappa 0.74), 3-way 0.73; faithfulness kappa 0.28 (7 of Qwen's and 3 of gpt-oss's flags were false alarms; one real error neither saw). Run 15 conclusions hold under both judges | In progress |
| 21 | Risk-coverage analysis (no new API calls): accuracy against coverage if the system answers only when signals say it is safe (grounding flag, reranker score, citations, abstain) | This decides whether an 'answer or hand to a human' mode is good enough for production | - | Done: no signal passes the registered rules; no cheap confidence gate (reranker AUROC about 0.65, +3 points at 80% keep, needs +5) |
| 22 | Cost autopilot: pre-router (non-LLM rules or small classifier) and cascade (cheap model, escalate on abstain / flags / disagreement), judged on accuracy against cost | Use the strong model only where it is needed | Data so far: flash-lite correct 0.40 vs helium 0.70 on 60 questions, equal wrong counts; v1's abstain marks the hard questions | Planned |
| 23 | Robustness suite (40-60 cases): pressure, sycophancy, false premises, prompt injection, PII, noisy and misspelled variants | What a real deployment meets; reported separately from the headline | - | Planned |
| 24 | Test split, once, with the frozen configuration (128 questions) | The only unbiased final number | - | Planned |
| 25 | Third insurer | The only real test of whether ingestion generalises | - | Planned |
| 26 | LLM gateway (retries, rate limits, fallback, per-call logs) and observability (Langfuse), then FastAPI, pgvector, answer cache, PII masking, structured logging, Docker, latency and cost per query | Turn a measured pipeline into a service | - | Planned |
| 27 | Optional: LoRA adaptation of the retriever or reranker with k-fold cross-validation on dev | Retrieval misses are the largest measured loss; only worth it if misses are not structural | - | Optional, after the miss report |
| 28 | Demo UI with citations, write-up, README and RUNLOG packaging | What a reader sees first; the method must be defensible at a whiteboard | - | Planned |