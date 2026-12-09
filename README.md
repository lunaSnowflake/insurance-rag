# Hinglish Health-Insurance RAG: an evaluation-first project

A question-answering system over **public** Indian health-insurance documents (policy wordings and IRDAI regulations),
built so that every component earns its place with a number in an ablation table.
Customers ask in English, Hindi and Hinglish; answers must cite the clause, and the system must refuse when the
document does not say.

> Status: **retrieval stage measured on the dev split.** Ingestion is done. The golden set has grown from 45 to 116
> questions and was made harder (see below). All retrieval rows (BM25, dense, hybrid, insurer scope, reranker) are
> measured on the 78 dev questions with gold (Run 4); best so far is hybrid + rerank20 (hit@5 0.99, MRR 0.90).
> Not yet done: the `--embed-field text` rows, the test split, raw-PDF fixed baseline.
> Generation, abstention, LLM-judge calibration and the serving layer are not built yet. Nothing here uses data
> from any employer; all sources are public (see `data/raw/sources.csv`).

## Why this project

Most RAG demos show a chat box and no evidence. This one starts from the evaluation: a hand-verified golden set,
fixed metrics, and one ablation row per design decision (chunking, retriever, embedding text, insurer filter,
reranker, Hinglish handling). If a component does not move a number, it does not ship.

## What exists today

| Stage | State |
|---|---|
| Layout-aware PDF ingestion (two structurally different insurers) | Done, 62 unit tests |
| Golden set: 116 questions, human-verified, one consistent noisy Hinglish/typo style, trap questions | Done (v4); growing toward 150-200 |
| Retrieval harness: BM25, dense (BGE-M3), hybrid (RRF), insurer filter, cross-encoder rerank, strict metrics, memory-safe one-run mode | Done, 14 unit tests (76 in total) |
| BM25 / insurer-filter rows on the 116-question set | Done (below) |
| Dense, hybrid, scope, rerank rows on the 116-question set (dev) | Done (Run 4 below) |
| Hinglish query rewrite | Next |
| Generation with citations and abstention | Not started |
| LLM-as-judge calibrated on hand labels | Not started |
| FastAPI / Docker / caching / latency and cost | Not started |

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

116 questions with gold chunk id(s), a short reference answer, and tags (type, language, difficulty, author,
insurer). Every row was **verified by the project author against the PDFs** (`verified_by_human`).

**How it was built (four rounds)**
1. **q001-q045**: short, clean questions drafted by an AI assistant from the real chunk text, phrased as a customer
   would, not in the policy's wording.
2. **q046-q116**: 71 harder questions in the style real users type: typos (`preium`, `hosptal`, `wating`), punctuation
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
   side-by-side review file is `data/eval/rewrite_review_q001_q045.csv`, and `wording_checked` marks rows whose new
   wording the author has yet to re-read. Facts that exist in both policies (grace period, free look, ...) keep a loose
   insurer cue ("niva", "icici lombard"); without one the question would be ambiguous between the two policies and
   the single gold chunk would be unfair. The previous version is archived in `data/eval/archive/`.

**What is in it**

| Type | Count | | Language | Count | | Author | Count |
|---|---|---|---|---|---|---|---|
| lookup | 57 | | English | 61 | | claude_draft | 45 |
| table | 19 | | Hinglish | 55 | | gemini_draft | 55 |
| cross-clause | 11 | | | | | user_draft | 16 |
| comparison | 11 | | | | | | |
| definition | 8 | | | | | | |
| no-answer | 10 | | | | | | |

- 50 of 116 questions need **two or more** gold chunks (cross-clause and comparison questions, plus multi-clause
  lookups). 80% of the round-2 questions name no insurer (they are about features that exist in only one policy);
  93% of the first 45 name one (they ask about facts both policies have).
- `author` records who drafted the wording (`claude_draft`, `gemini_draft`, `user_draft`); the first 45 were drafted by
  Claude and later reworded to the common style.
- **Trap questions** (no-answer, 10): a placeholder in the wording (`Rs. xxx` per day), a false premise (maternity
  waiting period in a policy that excludes maternity), a dynamic lookup (is this hospital in the network), an
  out-of-corpus topic (tax benefit under 80D), absent-from-wording items (claim settlement ratio, COVID), and a
  near-miss where the wording says "as per the Policy Schedule" with no number. They have no gold chunk; they are
  scored later on abstention, not on retrieval.
- **Dev / test split:** 85 dev (78 with gold chunks), 31 test (28 with gold). Tuning uses dev only; the test split is
  untouched until final numbers.
- Human verification caught real errors: e.g. two reference answers had drifted from "60 months" to "6 months" for the
  moratorium period; both policies say sixty continuous months.

**Known issues / open items**
- Four questions (q057, q069, q075, q080) had stray Devanagari or Arabic-script words from the rewriting step. The
  author reports fixing them in their working copy of the CSV. **That copy still has to be synced into `data/eval/`**;
  until then the repo copy still contains the stray words (this does not change gold chunks or answers).
- The author reports re-reading all reworded q001-q045 and setting `wording_checked=true` in their working copy (same
  sync caveat as above). q036 (LASIK) and q045 (COVID) are no-answer questions and were kept deliberately vague about
  power/treatment so they stay unanswerable.
- q116 is a weaker copy of q061 (it drops the "airline SMS came 8 hours before departure" detail the answer depends
  on); consider deleting it.
- Reference answers still use marketing feature names (that is fine for answers, not for queries).
- 116 is still small: one question moves a dev score by about 1.3 points. Target is 150-200.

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

## Results

### Run 3: BM25 and insurer scope on the 116-question set (dev, 78 questions with gold)

Real numbers on the style-aligned set; BM25 needs no model. Run 4 below reproduces these BM25 rows exactly.

| Row | hit@1 | hit@3 | hit@5 | hit@10 | recall@5 | full@5 | MRR | tok@5 |
|---|---|---|---|---|---|---|---|---|
| fixed512 + BM25 | 0.51 | 0.68 | 0.77 | 0.88 | 0.68 | 0.60 | 0.62 | 509 |
| fixed512 + BM25 + scope | 0.56 | 0.79 | 0.87 | 0.94 | 0.78 | 0.71 | 0.70 | 508 |
| clause + BM25 | 0.46 | 0.63 | 0.77 | 0.87 | 0.67 | 0.59 | 0.59 | 151 |
| clause + BM25 + scope | 0.59 | 0.79 | 0.85 | 0.94 | 0.76 | 0.68 | 0.71 | 166 |

What this shows:
1. **Insurer scoping helps BM25** (clause hit@1 0.46 -> 0.59, hit@5 0.77 -> 0.85, MRR 0.59 -> 0.71). Brand words
   ("Niva Bupa", "ICICI Lombard") are rare, so BM25 over-weights them, and short chunks that merely mention the brand
   outrank the real answer. Dropping the brand and searching one document removes that. Caveat: it only fires when a
   question names exactly one insurer (about 56% of all questions), and in a deployed product the user's policy would
   already be known.
2. **Question style is now controlled, but a difficulty gap remains, and it is a real one.** By author slice, clause
   BM25 gets hit@1 0.13 / hit@5 0.60 on the original-45 group and hit@1 0.65-0.73 / hit@5 0.82-0.89 on the later
   groups. After alignment the two groups have similar length and language mix, so the gap is no longer style. It comes
   from what is asked: the original 45 ask generic facts that both policies have (grace period, free look), where the
   right chunk competes with a near-identical clause from the other insurer and the question has few distinctive words;
   the later 71 ask about features that exist in one policy, with distinctive terms. Also, 35 of the 78 questions need
   2+ chunks and hit@k counts any one of them, which is lenient (full@5 is the strict view: 0.49 on multi-chunk
   questions vs 0.67 on single-chunk ones). Read results by slice, not just overall.
3. **Rewording the first 45 did not make BM25 look better** (their hit@5 went from 0.67 to 0.60), so the alignment did
   not leak retrieval-friendly words into the questions.
4. **Fixed windows still look good at hit@1** (0.51 vs 0.46) because a 512-token window covers several clauses and is
   credited for each; it reads about 3.4x the context (509 vs 151 tokens). The fairer comparison is on dense and hybrid
   (Run 1), where the blurry window embeddings lose clearly.

### Run 4: every retrieval row on the 116-question set (dev, 78 questions with gold), one command

Chunking: clause-aware, embedding text `(ctx)`. BGE-M3 on Apple M4 Air (MPS). Files: `results/ablation_dev_v4.csv`,
`results/misses_dev_v4.jsonl` (kept on the author's machine). The BM25 and BM25+scope rows match Run 3 to the digit,
so the harness is reproducible. `ms/q` is mean time per query (dense rows include the query embedding).

| Row | hit@1 | hit@3 | hit@5 | hit@10 | recall@5 | full@5 | MRR | tok@5 | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| clause(ctx) + BM25 | 0.46 | 0.63 | 0.77 | 0.87 | 0.67 | 0.59 | 0.59 | 151 | ~0 |
| clause(ctx) + dense | 0.62 | 0.77 | 0.85 | 0.95 | 0.76 | 0.67 | 0.72 | 171 | 34 |
| clause(ctx) + hybrid | 0.63 | 0.90 | 0.92 | 0.96 | 0.85 | 0.77 | 0.76 | 170 | 34 |
| **clause(ctx) + hybrid + rerank20** | **0.83** | **0.99** | **0.99** | **0.99** | **0.94** | **0.87** | **0.90** | 191 | 3211 |
| clause(ctx) + hybrid + rerank50 | 0.82 | 0.97 | 0.99 | 0.99 | 0.93 | 0.86 | 0.89 | 196 | 9567 |
| clause(ctx) + BM25 + scope | 0.59 | 0.79 | 0.85 | 0.94 | 0.76 | 0.68 | 0.71 | 166 | ~0 |
| clause(ctx) + dense + scope | 0.65 | 0.81 | 0.88 | 0.95 | 0.80 | 0.71 | 0.75 | 172 | 33 |
| clause(ctx) + hybrid + scope | 0.64 | 0.90 | 0.94 | 0.97 | 0.87 | 0.78 | 0.77 | 174 | 33 |
| clause(ctx) + hybrid + scope + rerank20 | 0.83 | 0.96 | 0.97 | 0.99 | 0.91 | 0.83 | 0.90 | 193 | 6082 |
| clause(ctx) + hybrid + scope + rerank50 | 0.82 | 0.96 | 0.96 | 0.99 | 0.90 | 0.82 | 0.89 | 198 | 9424 |

**Pool ceiling** (hybrid candidate pool; reranking cannot beat it):

| Pool | any-gold | all-gold |
|---|---|---|
| hybrid, 20 | 1.00 | 0.94 |
| hybrid, 50 | 1.00 | 0.99 |
| hybrid + scope, 20 | 1.00 | 0.92 |
| hybrid + scope, 50 | 1.00 | 0.97 |

What this shows:
1. **Dense beats BM25, hybrid beats both, mostly in ordering.** hit@5 0.77 -> 0.85 -> 0.92; hit@3 jumps to 0.90 for
   hybrid, but hit@1 stays near 0.63: the right clause is usually in the top 3 but not first.
2. **A reranker fixes the ordering.** Hybrid -> rerank20: hit@1 0.63 -> 0.83, MRR 0.76 -> 0.90, hit@5 0.92 -> 0.99,
   full@5 0.77 -> 0.87. This is the largest single gain in the table. Cost: about 3.2 s per query on MPS versus 34 ms.
3. **Pool 20 is enough; pool 50 is wasted latency.** The any-gold ceiling is already 1.00 at pool 20 and rerank50 is no
   better than rerank20 (hit@5 0.99 both, MRR 0.89 vs 0.90) at about 3x the time. Pool 50 only raises the all-gold
   ceiling (0.94 -> 0.99), and the reranker's full@5 (0.87) is far below even the pool-20 ceiling, so the limit is
   ranking and the 5-slot cut-off, not the pool.
4. **Insurer scope helps the first stage a little and the reranker not at all.** BM25 hit@5 0.77 -> 0.85, dense 0.85 ->
   0.88, hybrid 0.92 -> 0.94, but hybrid + rerank20 gets 0.99 without scope and 0.97 with it. With a reranker these
   differences are 1-2 questions (one question = 1.3 points), i.e. noise, so scope is not justified once the reranker
   is in; keep it only as a cheap option for the no-reranker path. Scope has a known cost: q105 (comparison) names one
   insurer but needs a chunk from both, so scope removes a gold chunk and lowers the all-gold ceiling (0.94 -> 0.92).
5. **The reranker lost one question that was in the pool.** Any-gold ceiling is 1.00 but hit@5 is 0.99 (77/78); the
   miss is in the `definition` slice (hit@5 0.86, 6/7) and is in `misses_dev_v4.jsonl` to be read, not yet analysed.
6. **Slices still differ.** After reranking, `gemini_draft` questions reach hit@1 1.00 while `claude_draft` reach 0.63
   (hit@3 1.00): the right clause is there but the near-duplicate from the other insurer sometimes ranks first. Hinglish
   is behind English at hit@5 for dense (0.76 vs 0.94) but reranking closes it (0.98 vs 1.00). `cross_clause` full@5 is
   stuck at 0.50 on every row: those questions need several chunks and the top-5 cut-off cannot hold them all; check
   `full@10` in the CSV before drawing a conclusion.
7. **Reranked context is slightly larger** (191 vs 170 tokens at 5 chunks), possibly because the reranker prefers longer,
   more complete clauses. Hypothesis, not tested.

Caveats specific to this run: latency is from one run on a laptop and is noisy (the scoped rerank20 row took 6.1 s vs 3.2 s
unscoped although it searches fewer chunks, which is unexplained and probably machine load); do not quote it as a
property of the method without re-timing. The differences between neighbouring rows are mostly 1-3 questions. These are
dev numbers used for choosing settings; the test split is still untouched.

### Run 1 (earlier set): dense and hybrid on 30 dev questions, with BGE-M3

Kept as a record. It used the first 45 questions only (30 with gold on dev), so it is **not comparable** to Run 3.

| Row | hit@1 | hit@3 | hit@5 | hit@10 | recall@5 | MRR | tok@5 |
|---|---|---|---|---|---|---|---|
| fixed512 + BM25 | 0.43 | 0.50 | 0.57 | 0.80 | 0.55 | 0.51 | 510 |
| fixed512 + dense | 0.23 | 0.40 | 0.43 | 0.53 | 0.43 | 0.32 | 510 |
| fixed512 + hybrid | 0.33 | 0.50 | 0.53 | 0.70 | 0.53 | 0.43 | 510 |
| clause + BM25 | 0.17 | 0.43 | 0.67 | 0.83 | 0.65 | 0.36 | 121 |
| clause + dense | 0.27 | 0.60 | 0.77 | 0.83 | 0.77 | 0.46 | 176 |
| clause + hybrid | 0.33 | 0.73 | 0.80 | 0.87 | 0.78 | 0.53 | 152 |
| clause(ctx) + dense | 0.50 | 0.70 | 0.80 | 0.87 | 0.78 | 0.62 | 180 |
| **clause(ctx) + hybrid** | **0.60** | **0.80** | **0.93** | **0.93** | **0.93** | **0.73** | 174 |

What it showed (to be re-tested on the larger set):
- Clause-aware chunks beat fixed windows with dense and hybrid retrieval (hit@5 0.93 vs 0.53) at about a third of the
  context. A 512-token window mixes several topics, so its embedding is blurry; dense was *worse* than BM25 on fixed
  windows.
- Hybrid beat either method alone: dense handles paraphrase, BM25 keeps exact tokens (numbers, codes).
- Embedding the breadcrumb helped (hybrid MRR 0.53 -> 0.73, hit@1 0.33 -> 0.60), probably because it carries the
  insurer and section. This is a hypothesis; the per-question misses files are the place to confirm it.
- Remaining misses were a two-document comparison (q031) and a Hinglish question where "hospital" pulled in the AYUSH
  hospital definition (q042).

## Caveats (read before quoting any number)

- **Small sample.** 78 dev questions with gold; differences of one or two questions are noise. Slices (e.g. 8
  comparison questions) are noisier still.
- **What is asked drives the score.** See finding 2 above. Report per-author, per-type and one-vs-several-chunk slices.
- **Fixed-chunk baseline is approximate.** It is cut from the clause chunks' cleaned text, not raw PDF text, so it
  gets some cleaning for free. A raw-PDF baseline is a TODO and should make the fixed rows slightly worse.
- **Fixed windows get generous credit.** A window counts as a hit for every clause it substantially covers.
  `tok@5` and `full@5` are reported next to hit@k for this reason.
- **BM25 tokenisation is English-only** (simple stop-list); Hinglish spelling variants are not normalised. That is a
  known gap, not a finding about BM25.
- **Golden-set authorship.** 100 of 116 questions were drafted by AI models from the chunk text, then verified by the
  project author; 16 were written by the author. Rows are tagged by author. The first 45 were reworded after I had seen
  BM25 results on them, for style only (checked: gold and answers unchanged, BM25 did not improve).
- **Non-authoritative duplicates count as misses.** The Niva side-panel chunk `panel-p34-1` ("Free look is a 30 days
  period...") is a correct paraphrase for q003, but only the authoritative clause `6.1.1` is gold. Retrieving the
  panel instead of the clause is scored as a miss, because answers must cite the policy wording.

## How to read the `results/misses_*.jsonl` files

One line per (retrieval row, question) where **no gold chunk was in the top 5**.
`rr` = 1 / rank of the best gold chunk (0 means not in the top 10; 0.11 means rank 9; 0.17 means rank 6).
`top1` = the chunk the system ranked first instead. The useful question for each line: is `top1` plausible but wrong
(a retrieval/wording problem), a short "magnet" chunk, or actually a valid answer the golden set did not list (a
labelling problem)? Magnet example: for q003 BM25 ranks Niva `4.43 Health Vouchers` first because the question says
"Niva Bupa" and that short chunk mentions the brand twice, while the real answer (`6.1.1`) never names the brand and
uses different words ("free look" vs "return/changed my mind"). Shorter chunks also get a larger score per matched
word. Fixes in this repo: the insurer filter (`+scope`), dense/hybrid retrieval, and reranking.

## Stack

Python, PyMuPDF (layout + tables), a small pure-Python BM25 (no external search dependency), BGE-M3 via
sentence-transformers (dense embeddings, cosine), reciprocal rank fusion (k0 = 60, depth 50), `bge-reranker-v2-m3`
cross-encoder.
Planned: Postgres + pgvector, FastAPI, plain Python rather than LangChain/LlamaIndex, Gemini embeddings as a
comparison row, an answer LLM and a different judge LLM with pinned model names.

## Repo layout

```
data/raw/sources.csv        source documents, UINs, URLs (PDFs not committed)
data/eval/golden_set.*      116 verified questions (CSV for review, JSONL for code)
data/eval/rewrite_review_q001_q045.csv  old vs new wording of the first 45 (for a quick read)
data/eval/archive/          earlier versions of the golden set
src/ingest/                 clause_splitter.py, layout.py, tables.py, peek_*.py (diagnostics)
src/eval/retrieval_eval.py  retrieval ablation harness (BM25, dense, hybrid, scope, rerank)
tests/                      unit tests (ingestion + eval)
results/                    ablation tables and per-question misses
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
  --out results/ablation_dev_v4.csv --misses results/misses_dev_v4.jsonl
```
Expect `retrieval_eval r6-2026-12-08 ...` as the first line of output. Use `--embed-field text` for the non-contextual clause rows. The first dense run downloads BGE-M3 (~2 GB) and caches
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

**Check you are running the current file.** The first line of output must read `retrieval_eval r6-...`. An older copy
of the script (no version line) lacks the memory fixes and will crash the same way.

## Next

1. Read `results/misses_dev_v4.jsonl` for the reranked rows (the one definition question, the `claude_draft` hit@1
   gap, q105); run once more with `--embed-field text` for the non-`(ctx)` rows so `(ctx)` has its own ablation row
   on this set; re-time latency on an idle machine. Decision so far: pool 20, no scope when reranking.
2. Clean the golden set: decide on q116; keep growing toward 150-200 with more author-written questions, including
   brand-less questions about facts both policies share (they need gold chunks from both).
3. Raw-PDF fixed-chunk baseline and a stricter fixed-window hit rule.
4. Hinglish query rewrite / normalisation; per-insurer retrieval for comparison questions (they need chunks from both
   documents and are the weakest slice).
5. Generation with clause citations and abstention (the 10 trap questions); LLM judge calibrated against hand labels.
6. Serving layer (FastAPI, Docker, caching, latency and cost per query); final numbers on the untouched test split.
7. Try the pipeline on a third insurer before claiming it generalises.