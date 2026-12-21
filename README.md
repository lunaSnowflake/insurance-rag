# Hinglish Health-Insurance RAG: an evaluation-first project

A question-answering system over **public** Indian health-insurance documents (policy wordings and IRDAI regulations),
built so that every component earns its place with a number in an ablation table.
Customers ask in English, Hindi and Hinglish; answers must cite the clause, and the system must refuse when the
document does not say.

> Status: **retrieval stage measured on the dev split.** Ingestion is done. The golden set has grown from 45 to 115
> questions and was made harder (see below). All retrieval rows (BM25, dense, hybrid, insurer scope, reranker) are
> measured on the 77 dev questions with gold, with confidence intervals (Run 6; Runs 4-5 are the first version on 78);
> best so far is hybrid(ctx) + rerank20 (hit@1 0.83, hit@5 0.99, MRR 0.90). Not yet done: the test split, running the raw-PDF fixed baseline (built).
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
| Golden set: 115 questions, human-verified, one consistent noisy Hinglish/typo style, trap questions | Done (v4); growing toward 150-200 |
| Retrieval harness: BM25, dense (BGE-M3), hybrid (RRF), insurer filter, cross-encoder rerank, strict metrics, memory-safe one-run mode, per-question output + confidence intervals | Done, 34 unit tests (111 in total) |
| BM25 / insurer-filter rows on the 115-question set | Done (below) |
| Dense, hybrid, scope, rerank rows, with confidence intervals (dev) | Done (Run 6 below) |
| Hinglish query rewrite (gemini-3.5-flash-lite, dev) | Done: not added to the pipeline (Run 7 below) |
| Answer generation with citations and abstention | Built and run once on dev (Run 8; cut-off replies being redone) |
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

## How each row works, step by step

Every row in the results tables is the same pipeline with one part swapped. First the part all rows share, then what
each row does in step B.

```
A RUN (all rows)
|
+-- A. SETUP, once
|     +-- A1. Read golden_set.jsonl. Keep split=dev, verified, has a gold chunk  -> 77 questions
|     |        (10 no-answer questions have no gold chunk, so retrieval cannot score them)
|     +-- A2. Read the two chunk files -> 432 chunks. Each chunk has:
|     |        text        = the clause as written
|     |        embed_text  = one-line breadcrumb + the clause   ("ReAssure 3.0 (Niva Bupa) | 4 Exclusions > 4.9 ...")
|     +-- A3. Build the search tools: a BM25 word index, and one vector per chunk (read from the .cache/ folder)
|     +-- A4. Turn every question into a vector ONCE and keep it, so later rows do not repeat the work
|
+-- B. FOR EACH OF THE 78 QUESTIONS, FOR EACH ROW  (what differs per row, see below)
|     +-- result: a ranked list of chunks, best first
|
+-- C. SCORE the list against the gold chunk(s) of that question  (same for every row)
|     +-- find the position of each gold chunk in the list
|     +-- hit@k   = 1 if ANY gold chunk is in the top k  (k = 1, 3, 5, 10), else 0
|     +-- full@k  = 1 if ALL gold chunks are in the top k
|     +-- recall@5 = share of the gold chunks found in the top 5
|     +-- rr      = 1 / position of the first gold chunk (position 1 -> 1.0, 4 -> 0.25, not in top 10 -> 0)
|     +-- tok@5   = size of the top-5 chunks;  ms = time taken
|
+-- D. AVERAGE over questions -> the "all" line, then again per slice (type, language, author, one vs many gold)
      +-- every (row, question) where no gold chunk is in the top 5 is written to the misses file
```

Example used below (the real question q001, gold chunk `nb-reassure30-pw:2.1.15`):
*"i pay my niva bupa reassure premium every month.. if i miss the due date by few days will my policy lapse? how many days grace do i get??"*
The numbers inside the examples are made up to show the arithmetic; the real ones are in the results tables.

**Row `BM25`** (keywords only, no model)
```
B. question -> ranked list
   +-- lower-case, split into words, drop filler words (the, is, how ...)
   +-- for each of the 432 chunks, add up a score for every question word the chunk contains:
   |      rare word (e.g. "grace", "lapse")  -> big points
   |      common word                         -> small points
   |      same word repeated                  -> a bit more, with a limit
   |      long chunk                          -> points are reduced (length correction)
   +-- sort chunks by score, highest first
```
Strength: exact words and numbers. Weakness: "niva" and "bupa" are rare words, so any short chunk that mentions the
brand scores high (the "magnet" chunks in the misses file). No sense of meaning ("lapse" vs "policy ends").

**Row `dense`** (meaning, BGE-M3)
```
B. question -> ranked list
   +-- BGE-M3 turns the question into a vector (a list of 1024 numbers = a point in "meaning space")
   +-- every chunk also has a 1024-number vector, made by the SAME BGE-M3 model (see note below)
   +-- similarity of the question to each chunk = dot product of the two vectors (cosine, as they are length 1)
   +-- sort chunks by similarity, highest first
```
**Note: chunks are converted with BGE-M3 too, just earlier.** The chunk text never changes, so all 432 chunks are
converted once, in step A3 of the first run, and saved in `.cache/embeddings/` (one file per set of texts; the file name is
a hash of the model name and the exact texts, so changing `text` to `embed_text`, or editing a chunk, makes a new file
automatically). Later runs just load the file. Only the question is new each time, so only the question is converted
while searching. It must be the same model for both sides: a vector is only comparable with vectors from the model
that made it, as two different models use different "maps". Every vector has 1024 numbers, so a question and a chunk can be
compared with one multiplication. This is also why `ms/q` for dense (about 34 ms) is mostly the time to convert one question.
Strength: paraphrase, Hinglish ("grace" ~ "late payment allowed"). Weakness: can pick a clause on the same topic
that answers a different question (see the near-miss examples in "How to read the misses").

**Row `hybrid`** (BM25 + dense, merged by rank)
```
B. question -> ranked list
   +-- run BM25  -> its top 50 list
   +-- run dense -> its top 50 list
   +-- each list gives every chunk points = 1 / (60 + position in that list)
   +-- add the points a chunk got from the two lists, sort by the total
```
Example: chunk A is 1st in BM25 and 3rd in dense: 1/61 + 1/63 = 0.0164 + 0.0159 = 0.0323.
Chunk B is 2nd in BM25 and 1st in dense: 1/62 + 1/61 = 0.0161 + 0.0164 = 0.0325. B wins: being good in both lists beats
being very good in one. Only the positions matter, so the two different score scales never have to be compared.

**Where does the 60 come from?** It is the constant `k0` of Reciprocal Rank Fusion, from the paper that introduced the
method (Cormack, Clarke and Buttcher, SIGIR 2009), where it was picked by trying values on their test collections; it
has been the usual default since. It is a smoothing knob, not a law. Without it (`1 / position`), rank 1 would score
1.0 and rank 2 only 0.5: one list's favourite would nearly always win. With 60, rank 1 scores 0.01639 and rank 2
0.01613, only 1.6% less, so the fused result depends on *agreement between lists*, not on one list's top pick. A small
value (say 5) makes the top positions dominate; a large value (say 1000) makes every position count almost the same.
**We have not tuned it on our data**; it is a default. Because the golden set is small, changing it to whatever scores best
on dev would be over-tuning. If tested, it goes in as a sensitivity row (`k0` = 10 / 60 / 100) to show the result does
not depend on it, not as a search for the best value.

**Rows `hybrid + rerank20` and `hybrid + rerank50`** (two-stage funnel)
```
B. question -> ranked list
   +-- stage 1: hybrid gives a pool of N candidates   (N = 20 or 50)
   +-- stage 2: the cross-encoder bge-reranker-v2-m3 reads each pair "question + chunk" TOGETHER
   |            and gives one relevance score per pair   (N pairs per question)
   +-- sort the N candidates by that score; the top ones are the answer list
```
The first stage compares two summaries (vectors) that were made separately. The cross-encoder reads the question and
the clause side by side, so it catches "which clause actually answers this". It is too slow to run on all 432 chunks
(or 100,000 in a real system), so it only sees the N that hybrid shortlisted. It cannot find a chunk outside the pool;
that is the pool ceiling. `rerank20` = 20 pairs per question (about 3 s here), `rerank50` = 50 pairs (about 9 s).

**Rows with `+scope`** (add a step before B; works with any retriever above)
```
B. question -> ranked list
   +-- look for brand words:  niva|bupa|reassure -> Niva Bupa document;  icici|lombard -> ICICI document
   +-- exactly ONE insurer named?
   |      yes -> make a brand-stripped copy of the question, search ONLY that insurer's chunks with the copy
   |             "i pay my niva bupa reassure premium ..." -> "i pay my premium every month.. if i miss the due date ..."
   |             then continue as BM25 / dense / hybrid / hybrid + rerank on the smaller set
   |      no (none or both named) -> do nothing, search all 432 chunks with the original question
```
Why strip the brand: inside one insurer's document the brand word does not help find the right clause, and BM25 gives
it too much weight.

### About the "38 brand-stripped copies"

- **What they are:** 38 of the 77 dev questions name exactly one insurer. For those, `strip_brand()` makes a second
  version of the question with the brand words removed (shown above). The other 40 name none or both and are searched
  as written.
- **When they are made:** while the program runs, nothing is saved. Step A4 makes them once so BGE-M3 turns them into
  vectors only once; the same function runs again inside the `+scope` rows. They are not new questions and are not in
  the golden set.
- **Why `n` stays 78:** `n` counts questions. A question is still one question whether it is searched with its
  original wording or the stripped copy. "115 distinct questions" in the output is 77 originals + 38 stripped copies
  (116 = 78 + 38 in the first runs, before q116 was removed) = the number of texts BGE-M3 has to turn into vectors (the 78 originals are for the rows without `+scope`).
- **Where they are used:** only in the `+scope` rows (bm25, dense, hybrid and both rerank rows: the cross-encoder also
  reads the stripped copy). Rows without `+scope` never see them.

## Results

### Run 3: BM25 and insurer scope on the first 116-question version (dev, 78 questions with gold)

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

### Run 4: every retrieval row on the first 116-question version (dev, 78 questions with gold), one command

Superseded for the final reading by Run 6 (same rows, cleaned set, with confidence intervals). Kept as the record of how the findings first appeared; note that some of its findings do not survive the paired tests in Run 6.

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

### Run 5: does the breadcrumb (`embed_text`) help? Same command with `--embed-field text` (first version, dev, 78 questions)

Same chunks, questions and rows as Run 4; the only change is what the models read: the bare clause (`text`) instead of
breadcrumb + clause (`(ctx)`). BM25 reads bare text in both, so its rows are identical (a free check). Columns are
`hit@1 / hit@5 / full@5 / MRR`.

| Row | `text` | `(ctx)` |
|---|---|---|
| dense | 0.54 / 0.88 / 0.74 / 0.69 | 0.62 / 0.85 / 0.67 / 0.72 |
| hybrid | 0.55 / 0.92 / 0.82 / 0.70 | 0.63 / 0.92 / 0.77 / 0.76 |
| hybrid + rerank20 | 0.69 / 0.96 / 0.82 / 0.79 | **0.83 / 0.99 / 0.87 / 0.90** |
| hybrid + rerank50 | 0.67 / 0.91 / 0.76 / 0.77 | 0.82 / 0.99 / 0.86 / 0.89 |
| dense + scope | 0.63 / 0.94 / 0.79 / 0.77 | 0.65 / 0.88 / 0.71 / 0.75 |
| hybrid + scope | 0.67 / 0.92 / 0.81 / 0.78 | 0.64 / 0.94 / 0.78 / 0.77 |
| hybrid + scope + rerank20 | 0.79 / 0.99 / 0.85 / 0.88 | 0.83 / 0.97 / 0.83 / 0.90 |
| hybrid + scope + rerank50 | 0.79 / 0.99 / 0.81 / 0.87 | 0.82 / 0.96 / 0.82 / 0.89 |

Pool ceiling with `text`: pool 20 any-gold 0.99 / all-gold 0.92; pool 50 any-gold 1.00 / all-gold 0.99 (with `(ctx)`:
1.00 / 0.94 and 1.00 / 0.99).

What this shows:
1. **With the reranker and no scope, the breadcrumb clearly helps ordering:** hit@1 0.69 -> 0.83, MRR 0.79 -> 0.90, hit@5
   0.96 -> 0.99. That is about 11 more questions with the right clause at rank 1, well beyond noise (1 question = 1.3
   points). The reranker also reads the breadcrumb.
2. **In the first stage the result is mixed.** `(ctx)` gives better top-1 ordering (hybrid hit@1 0.55 -> 0.63, MRR 0.70
   -> 0.76) but the same hit@5 (0.92) and a *lower* full@5 (0.82 -> 0.77); dense hit@5 is 0.88 with `text` vs 0.85 with
   `(ctx)`. So the earlier claim (Run 1) that the breadcrumb helps holds for ordering and for the reranker, not for
   "is the clause somewhere in the top 5". A possible reason, not tested: the breadcrumb makes sibling clauses of one
   section look alike, so they crowd each other.
3. **With `+scope` the gap shrinks or reverses** (hybrid + scope + rerank20: hit@5 0.99 `text` vs 0.97 `(ctx)`, MRR
   0.88 vs 0.90, within noise). Hypothesis: much of the breadcrumb's value is that it tells the model which insurer a
   clause belongs to, and scope gives that information another way. Consistent with the data, not proven.
4. **A bigger pool hurts `text`:** rerank50 is worse than rerank20 (hit@5 0.91 vs 0.96; the definition slice drops from
   0.86 to 0.71), probably because more look-alike clauses reach the reranker. With `(ctx)` the two are equal. Pool 20
   stays the choice.
5. **Decision:** keep `(ctx)` as the default: best single pipeline is hybrid(ctx) + rerank20 without scope, and it does
   not depend on the user naming the insurer. Both settings are now backed by a row.

**File-name warning:** this run was started with the same `--out results/ablation_dev_v4.csv` as Run 4, so it
overwrote that file on the author's machine. Use a new name per run (for example `ablation_dev_v4_text.csv`).

### Run 6 (current reading): cleaned 115-question set, 95% ranges and paired tests (dev, 77 questions with gold)

Same command as Runs 4-5 plus `--per-question`, then `compare_rows.py`. Changes since Run 4: q116 removed, stray-script
words fixed (so the dev set is 77 questions), and `ms/q` is from a different session. Misses file: identical to Run 4's.
Each cell is the score with its 95% range in brackets (`(ctx)` embeddings).

| Row | hit@1 | hit@5 | full@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.45 [0.34-0.57] | 0.77 [0.68-0.86] | 0.58 [0.47-0.69] | 0.58 [0.49-0.67] |
| BM25 + scope | 0.58 [0.47-0.69] | 0.84 [0.75-0.92] | 0.68 [0.57-0.78] | 0.71 [0.62-0.79] |
| dense | 0.61 [0.51-0.71] | 0.84 [0.77-0.92] | 0.66 [0.56-0.77] | 0.72 [0.64-0.80] |
| dense + scope | 0.65 [0.55-0.75] | 0.88 [0.81-0.95] | 0.70 [0.60-0.81] | 0.75 [0.67-0.83] |
| hybrid | 0.62 [0.51-0.73] | 0.92 [0.86-0.97] | 0.77 [0.66-0.86] | 0.75 [0.68-0.83] |
| hybrid + scope | 0.64 [0.53-0.74] | 0.94 [0.87-0.99] | 0.78 [0.69-0.87] | 0.76 [0.69-0.84] |
| **hybrid + rerank20** | **0.83 [0.74-0.91]** | **0.99 [0.96-1.00]** | **0.87 [0.79-0.94]** | **0.90 [0.84-0.95]** |
| hybrid + rerank50 | 0.82 [0.73-0.90] | 0.99 [0.96-1.00] | 0.86 [0.78-0.94] | 0.89 [0.83-0.94] |
| hybrid + scope + rerank20 | 0.83 [0.74-0.91] | 0.97 [0.94-1.00] | 0.83 [0.74-0.91] | 0.89 [0.84-0.95] |
| hybrid + scope + rerank50 | 0.82 [0.73-0.90] | 0.96 [0.91-1.00] | 0.82 [0.73-0.90] | 0.88 [0.82-0.94] |

Neighbouring rows overlap a lot, which is why the paired test matters. Every row against **hybrid**, on the same 77
questions. Cell = difference (A minus hybrid), then how many questions only A got right vs only hybrid got right. Verdict:
**clear** = the range of the difference excludes 0 *and* the exact sign test has p < 0.05; **borderline** = only one of
the two says so; **unclear** = neither. (MRR has no sign test, so its verdict uses the range only.)

| A (vs hybrid) | hit@1 | hit@5 | full@5 | MRR |
|---|---|---|---|---|
| BM25 | -0.17 (6 vs 19) clear | -0.16 (1 vs 13) clear | -0.18 (2 vs 16) clear | -0.17 clear |
| BM25 + scope | -0.04 (8 vs 11) unclear | -0.08 (1 vs 7) borderline | -0.09 (2 vs 9) borderline | -0.05 unclear |
| dense | -0.01 (9 vs 10) unclear | -0.08 (2 vs 8) unclear | -0.10 (3 vs 11) borderline | -0.04 unclear |
| dense + scope | +0.03 (10 vs 8) unclear | -0.04 (1 vs 4) unclear | -0.07 (2 vs 7) unclear | -0.01 unclear |
| hybrid + scope | +0.01 (4 vs 3) unclear | +0.01 (1 vs 0) unclear | +0.01 (1 vs 0) unclear | +0.01 unclear |
| rerank20 | **+0.21 (19 vs 3) clear** | +0.07 (5 vs 0) borderline | +0.10 (9 vs 1) clear | +0.15 clear |
| rerank50 | +0.20 (18 vs 3) clear | +0.07 (5 vs 0) borderline | +0.09 (8 vs 1) clear | +0.14 clear |
| scope + rerank20 | +0.21 (20 vs 4) clear | +0.05 (4 vs 0) borderline | +0.07 (7 vs 2) unclear | +0.14 clear |
| scope + rerank50 | +0.20 (19 vs 4) clear | +0.04 (3 vs 0) unclear | +0.05 (6 vs 2) unclear | +0.13 clear |

What survives, and what does not:
1. **Solid: reranking fixes the ordering.** Rank-1 correct goes up by 21 points (19 questions gained, 3 lost) and MRR by
   0.15. The hit@5 gain (+0.07, 5 vs 0) is only borderline because hybrid already had the right clause in its top 5 for
   92% of questions; most of what the reranker adds is putting it first.
2. **Solid: hybrid beats BM25** on every metric (hit@5: 13 questions gained, 1 lost).
3. **Not established: hybrid vs dense.** hit@5 0.92 vs 0.84 looks big, but it is 8 questions vs 2 (p = 0.11, range touches
   0); only full@5 is borderline. In Runs 4-5 this looked like a clear win; it is a lead to test on more questions.
4. **Not established: insurer scope** for anything except BM25. With hybrid it changes one question; with dense the
   result is unclear; with the reranker it adds nothing (hit@5 0.97 with scope vs 0.99 without). The Run 4 reading that
   scope "helps the first stage a little" was within noise for dense and hybrid. The BM25 benefit is real (Run 3).
   Scope also needs the user to name the insurer, which the reranker pipeline does not. **Scope is out of the default
   pipeline.**
5. **Pool 20 vs 50:** rerank50 is never better than rerank20 (same direction, lower or equal on every metric) and costs
   about 3x the time (16 s vs 4.7 s per query on MPS). Compared pairwise (rerank50 minus
   rerank20, 77 questions): hit@5 is identical (0 questions differ), hit@1 differs on 1 question (rerank20 ahead), full@5 on
   3 (1 vs 2), MRR -0.010 [-0.025, 0.000]. All unclear: there is no evidence that the bigger pool helps at all.
6. **Latency is not stable.** Same code and machine: rerank20 took 3.2 s per query in Run 4, 4.7 s in Run 6 and 6.4 s in the
   `text` run; dense took 38 ms vs 94 ms. Read latency as an order of magnitude (tens of ms vs several seconds), not as a
   per-row number, until it is re-timed on an idle machine.
7. Caution on small differences: when a gain comes from only 4-5 questions the percentile range can be narrower than the
   truth, so the exact sign test is the safer check; hence "borderline" when they disagree.

Breadcrumb ablation on the same set (`text` run; `hit@1 / hit@5 / full@5 / MRR`, no ranges yet because the `text`
per-question file has not been compared):

| Row | `text` | `(ctx)` |
|---|---|---|
| dense | 0.53 / 0.88 / 0.74 / 0.69 | 0.61 / 0.84 / 0.66 / 0.72 |
| hybrid | 0.55 / 0.92 / 0.82 / 0.70 | 0.62 / 0.92 / 0.77 / 0.75 |
| hybrid + rerank20 | 0.69 / 0.96 / 0.82 / 0.79 | **0.83 / 0.99 / 0.87 / 0.90** |
| hybrid + rerank50 | 0.66 / 0.91 / 0.75 / 0.77 | 0.82 / 0.99 / 0.86 / 0.89 |
| hybrid + scope + rerank20 | 0.79 / 0.99 / 0.84 / 0.87 | 0.83 / 0.97 / 0.83 / 0.89 |

Paired test, `(ctx)` minus `text`, hybrid + rerank20, no scope (77 questions):

| Metric | Difference | Questions only `(ctx)` / only `text` got right | Verdict |
|---|---|---|---|
| hit@1 | +0.143 [+0.065, +0.234] | 12 / 1 (p = 0.003) | clear |
| hit@5 | +0.026 [-0.026, +0.078] | 3 / 1 (p = 0.625) | unclear |
| full@5 | +0.052 [-0.026, +0.130] | 7 / 3 (p = 0.344) | unclear |
| MRR | +0.111 [+0.060, +0.167] | | clear |

So the breadcrumb is a real, measured gain for **ordering** (the right clause first) and has no measurable effect on
whether it lands in the top 5. One more row to be honest about: `text` + scope + rerank20 reaches hit@5 0.99 [0.96-1.00]
and hit@1 0.79 [0.70-0.88], not distinguishable from `(ctx)` without scope (0.99 / 0.83); that pair was not tested.
`(ctx)` is kept because it does not depend on the question naming the insurer.

**Decision (confirmed by the paired tests):** `(ctx)` embeddings, hybrid retrieval, rerank with pool 20, no scope.
Notes: (1) "no scope" is about detecting the brand in the question text. A deployed product knows the user's policy, so
filtering to that policy's document is available for free; its measured effect here is small (hybrid: 1 question), so
it is a cleanliness and speed choice, not an accuracy claim. (2) These are dev-set numbers on 77 questions; the test
split is untouched and the choice stays open to the Hinglish-rewrite and per-insurer-retrieval experiments.

### Run 7: Hinglish query rewrite results (dev, 77 questions with gold, gemini-3.5-flash-lite, prompt `58ba0cc3`, run once)

Each rewrite row is compared with its own base row (paired, 95% range, exact sign test; "a vs b" = questions the rewrite
fixed vs questions it broke).

| Base row | Variant | hit@1 change | hit@5 change | MRR change | Verdict |
|---|---|---|---|---|---|
| BM25 | +rw | not clear | +0.065 (8 vs 3, p=0.23) | not clear | unclear |
| BM25 | +rw+orig | not clear | +0.078 (7 vs 1, p=0.07) | +0.065 [0.010, 0.122] | borderline |
| dense | +rw / +rw+orig | not clear | +0.052 (7 vs 3 / 8 vs 4) | not clear | unclear |
| hybrid | +rw | not clear | not clear | not clear | unclear |
| hybrid | +rw+orig | +0.078 (8 vs 2, p=0.11) | not clear | +0.049 [0.005, 0.096] | borderline |
| hybrid + rerank20 (the pipeline we use) | +rw | +0.026 (6 vs 4) | 1.00 vs 0.99 (1 vs 0, probably q094) | not clear | unclear |
| hybrid + rerank20 | +rw+orig | -0.026 | not clear | not clear | unclear |

Hinglish-only slice (42 questions): nothing is clear in any row.

**Reading it (simple version).**
- Almost every number moves in the good direction for BM25, dense and hybrid, by about 4 to 8 points. That fits H1/H2.
- But with 77 questions that size of change is within noise: only two rows have a range that just clears 0 (lower ends
  0.010 and 0.005), and the sign tests do not agree. We ran about 32 comparisons, so one or two such results are expected
  by luck alone. They are leads, not findings.
- In the pipeline we actually use (hybrid + rerank20) the rewrite changes nothing we can measure. That fits H3: the
  reranker already reads Hinglish.
- **Cost:** about 2.3 s extra per query on average (about 1.2 s for English questions, 3.3 s for Hinglish), on top of
  7.9 s for rerank20 in the same session.
- **Decision under the rule fixed beforehand:** the rewrite is **not** added to the default pipeline. The rule needs a clear
  gain on the row that ships, and there is none. Only the first-stage rows show leads, and we do not ship those alone.
- To confirm a real +5-point effect we would need roughly 150 to 200 questions. The prompt was used once and not edited, so
  dev has not been used to tune it. If we ever re-test, it is a pre-registered secondary row (rerank20 with and without
  rewrite) in the final test run, not a reason to touch the prompt now.
- Rate limits: the rewrite script waits and retries on HTTP 429/5xx (using the server's `Retry-After` when sent, else 3, 6,
  12, 24 s), pauses 1 s between calls, and saves each rewrite as it goes. If it still stops (for example the daily quota
  is used up), run the same command again and it resumes. Progress bars (tqdm) show in a terminal and are skipped in logs.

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

## Experiment: Hinglish query rewrite (Run 7: result is "not shipped")

**What it is.** Before retrieval, an LLM rewrites the customer's question as one plain English question: typos fixed,
Hindi words translated, slang and abbreviations expanded, numbers and insurer/plan names kept exactly. The point is the
failures we saw: BM25 only understands English words, and questions like "mera saga bhai qualified surgeon hai..." never
use the policy's words ("immediate family", "Medical Practitioner").

**How it fits in the pipeline.**
```
rewrite_queries.py  (once, saved to a file)          retrieval_eval.py --rewrites FILE  (as many times as needed)
  for each question:                                   for each question, for each base row (bm25, dense, hybrid, hybrid+rerank20):
    LLM sees ONLY the question text                      baseline row : search with the original question
    -> one English line + time taken                     +rw          : search with the rewrite only
    -> data/eval/rewrites/<name>.jsonl                   +rw+orig     : search with "original question + rewrite"
       (first line records provider, model id,           (the reranker also reads whichever text was used;
        prompt id, temperature)                           the rewrite's own time is added to ms/q)
```
Why save it: an LLM call is slow, costs quota and is not reproducible; a saved file makes every later run identical. Why two
variants: replace can lose useful original tokens (a typo that is also a brand spelling, a number format); append keeps
them.

**Rules fixed before any result exists (so the test cannot be bent afterwards).**
- The rewriter sees only the question text: never gold chunks, answers, splits or retrieval results.
- The prompt is versioned (`PROMPT_ID`, a hash stored in the file). It contains no question from the golden set. If it
  is edited after seeing dev results, that is a new version and a new row, and the dev set has then been used to pick the
  prompt; that must be stated next to the number.
- Dev only: `--split test` is refused unless `--allow-test` is passed, which is for the final run.
- Same model id for dev and test. No default model id on purpose: the result is only meaningful with the exact model named.
- **Hypotheses.** H1: BM25 gains most (English-only keyword search). H2: dense and hybrid gain a little (BGE-M3 already
  reads Hinglish). H3: the reranker row gains little or nothing, except possibly at hit@1. Risk: rewrites that drift
  (wrong translation) hurt specific questions.
- **Decision rule.** A rewrite row ships only if, against its own base row (paired, 77 dev questions), at least one of
  hit@1 / MRR / hit@5 is **clear** (range excludes 0 and sign test p < 0.05) and none of hit@1, hit@5, full@5, MRR is
  clearly worse. Extra latency (one LLM call per question, stored per question in the file and added to ms/q) is reported
  next to the gain; a gain under the noise level does not justify a second model call per query. The Hinglish slice
  (`--where language=hinglish`, 42 questions) is read as supporting evidence only.

**Run it** (needs a Gemini or Anthropic key; standard library only, no installs):
```
export GEMINI_API_KEY=...            # or ANTHROPIC_API_KEY=... with --provider anthropic
# 1. look at the prompt, then eyeball 3 rewrites before paying for all of them
python src/eval/rewrite_queries.py --golden data/eval/golden_set.jsonl --split dev --verified-only \
  --provider gemini --model <exact model id> --out data/eval/rewrites/dev_trial.jsonl --limit 3
# 2. all dev questions (84 calls; resumes if interrupted)
python src/eval/rewrite_queries.py --golden data/eval/golden_set.jsonl --split dev --verified-only \
  --provider gemini --model <exact model id> --out data/eval/rewrites/dev_gemini_v1.jsonl
# 3. the ablation: baseline rows and rewrite rows in one run
python src/eval/retrieval_eval.py \
  --chunks data/processed/nb-reassure30-pw.chunks.jsonl data/processed/icici-chi-pw.chunks.jsonl \
  --golden data/eval/golden_set.jsonl --split dev --verified-only \
  --retrievers bm25 dense hybrid --rerank 20 --embed-field embed_text --sets clause \
  --rewrites data/eval/rewrites/dev_gemini_v1.jsonl --rewrite-mode replace append \
  --out results/ablation_dev_v6_rw.csv --misses results/misses_dev_v6_rw.jsonl \
  --per-question results/perq_dev_v6_rw.jsonl
# 4. every rewrite row against its own base row, with ranges and sign tests
python src/eval/compare_rows.py --perq results/perq_dev_v6_rw.jsonl --vs-base +rw +rw+orig
python src/eval/compare_rows.py --perq results/perq_dev_v6_rw.jsonl --vs-base +rw +rw+orig --where language=hinglish
```
Tested here: the prompt, response parsing, retries, resume, test-split refusal, model-change refusal, and the harness rows
(end to end with an offline stand-in rewriter that returns the question unchanged, which reproduced the baseline numbers
exactly). **Not tested here:** the live Gemini / Anthropic calls (no network from the build environment). If step 1
errors or returns empty text, the message says which; some models spend the token limit on hidden "thinking" (try a
non-thinking model).

## Error bars and paired comparison (`src/eval/compare_rows.py`)

**The problem.** The tables give one number per row, e.g. hit@5 = 0.77. With 77 questions that number would move if we
had asked 78 *different* questions of the same kind. How much? About +/-0.09 for a score near 0.8. So "0.85 vs 0.77" could
be a real gain or luck, and the table alone cannot say.

**Step 1: save the per-question scores.** `--per-question FILE` writes one line for every (row, question): the raw
0/1 results (did this row get a gold chunk in the top 1 / 3 / 5 / 10, all gold chunks in the top 5 / 10) and the
reciprocal rank. The table is just the average of these lines, so nothing new is measured; the detail that the
average hides is kept. Example lines (shortened):
```
{"row": "clause+bm25",       "id": "q001", "hit@1": 0.0, "hit@5": 1.0, "full@5": 1.0, "mrr": 0.25, ...}
{"row": "clause+bm25+scope", "id": "q001", "hit@1": 1.0, "hit@5": 1.0, "full@5": 1.0, "mrr": 1.0,  ...}
```

**Step 2: an error bar on each row (bootstrap).** Pretend the 77 questions are a sample of all questions people
might ask. Redraw 77 questions *with replacement* from them (some appear twice, some not at all), recompute the score, and
repeat 10,000 times. The middle 95% of those 10,000 scores is the interval. Fewer questions give a wider interval.

**Why recompute the score if a question's score never changes?** It does not change, and nothing is re-run: Q1's 0/1
result was saved once in the per-question file and is only looked up. What changes in each redraw is *which questions
fill the 77 slots, and how many times*. One draw may contain a hard question three times and miss an easy one, the
next the reverse, so the average moves. The spread of those 10,000 averages is the answer to "how much does the score
depend on which questions we happened to have?". Tiny example, 5 questions scoring `[1, 1, 1, 0, 0]` (average 0.6):
draw A picks Q1, Q2, Q3, Q3, Q1 -> `[1,1,1,1,1]` = 1.0; draw B picks Q4, Q5, Q4, Q1, Q5 -> `[0,0,0,1,0]` = 0.2; draw C
picks Q2, Q4, Q1, Q3, Q5 -> 0.6. Real example from Run 6: reranked hit@5 is 76 of 77 (0.99); the one miss is q094. A
draw leaves q094 out about 37% of the time (score 1.00), includes it once about 37% (0.99) and twice or more about 26% (0.97
or lower), so the range comes out as 0.96-1.00. It simulates "a different set of questions from the same kind of
source"; it does not add information, and it cannot correct a golden set that is itself skewed.

**Step 3: compare two rows on the same questions (paired).** Two rows answered the *same* questions, so look at each
question: both right, both wrong, only A right, only B right. Only the last two kinds say which row is better. Real
example, BM25 against BM25 + scope on the 78 dev questions of the first version (not a model run; BM25 needs none):

| | clause + BM25 | clause + BM25 + scope |
|---|---|---|
| hit@5 | 0.77 (95% range 0.68-0.86) | 0.85 (0.77-0.92) |

The two ranges overlap, which looks like "can't tell". But question by question: scope got **6 questions right that plain
BM25 got wrong, and plain BM25 got none right that scope got wrong** (the other 72 are ties). The difference is +0.077
with range +0.026 to +0.141, which excludes 0, and an exact sign test on 6-vs-0 gives p = 0.031. Same for hit@1
(10 vs 0, p = 0.002). So scope really helps BM25. Judging by overlapping error bars would have missed this; the paired
view is more sensitive because it ignores the 72 questions that tell us nothing.

The same logic cuts the other way: if one row wins 3 questions and loses 2, the paired range includes 0 and the honest
reading is "no evidence of a difference", however the averages look.

**How to run it** (after a harness run with `--per-question`):
```
python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl                       # every row with a 95% range
python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl --baseline "clause(ctx)+hybrid"   # all rows vs hybrid
python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl --where language=hinglish          # one slice
python src/eval/compare_rows.py --perq results/perq_dev_v5_ctx.jsonl results/perq_dev_v5_text.jsonl \
    --pairs "perq_dev_v5_ctx:clause(ctx)+hybrid+rerank20" "perq_dev_v5_text:clause+hybrid+rerank20"        # ctx vs text
```
Limits to remember: each comparison is its own test, so with many pairs a few will look significant by chance (treat an
isolated win as a lead and read the question lines); intervals describe questions *like these*, not the real
distribution of customer questions; and a paired test cannot repair a golden set that is skewed in what it asks.

## Caveats (read before quoting any number)

- **Small sample.** 77 dev questions with gold; differences of one or two questions are noise. Slices (e.g. 8
  comparison questions) are noisier still.
- **What is asked drives the score.** See finding 2 above. Report per-author, per-type and one-vs-several-chunk slices.
- **Fixed-chunk baseline is approximate.** It is cut from the clause chunks' cleaned text, not raw PDF text, so it
  gets some cleaning for free. A raw-PDF baseline is a TODO and should make the fixed rows slightly worse.
- **Fixed windows get generous credit.** A window counts as a hit for every clause it substantially covers.
  `tok@5` and `full@5` are reported next to hit@k for this reason.
- **BM25 tokenisation is English-only** (simple stop-list); Hinglish spelling variants are not normalised. That is a
  known gap, not a finding about BM25.
- **Golden-set authorship.** 100 of 115 questions were drafted by AI models from the chunk text, then verified by the
  project author; 15 were written by the author. Rows are tagged by author. The first 45 were reworded after I had seen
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

### Reading the Run 4 misses file (`(ctx)` rows, 78 dev questions)

Each line is one (row, question) pair where no gold chunk was in the top 5. `rr` 0.17 = best gold chunk at rank 6,
0.14 = rank 7, 0.11 = rank 9, 0 = not in the top 10.

| Row | Misses (of 78) | What the misses look like |
|---|---|---|
| BM25 | 18 | `nb-reassure30-pw:4.43` (Health Vouchers, mentions the brand) is the wrong first answer for 5 of them (q002, q010, q011, q030, q031); ICICI `d.13.c` wellness for 3 (q018, q023, q039); the ICICI consumer-price illustration for 2 (q017, q079). Short brand-mentioning chunks win. |
| dense | 12 | 10 of 12 are Hinglish. 8 of 12 are near misses (gold at rank 6-7, just outside the top 5); only 4 are not in the top 10 (q023, q072, q089, q113). Meaning is roughly right, the order is not. |
| hybrid | 6 | q017, q019, q023, q026, q089, q094 |
| BM25 / dense / hybrid + scope | 12 / 9 / 5 | Scope helps (BM25 18 -> 12, dense 12 -> 9, hybrid 6 -> 5; q019 is fixed in hybrid). In BM25 the comparison questions q030 and q031 still lose to `4.43`: they need both insurers, so scope does not fire for them. |
| hybrid + rerank20 and rerank50 | 1 / 1 | only **q094** |
| hybrid + scope + rerank20 / 50 | 2 / 3 | q094, q026 (and q023 for rerank50) |

What the reranker fixed: of the 6 hybrid misses (q017, q019, q023, q026, q089, q094) it fixed 5, leaving only q094.

The stubborn ones, with what the top result was (checked against the chunk text):
- **q026** (accident, both hands cut, how much %): gold is the *Permanent Total Disability* table (`table-p15-1`, any 2
  limbs). The system returns the sibling *Permanent Partial Disability* table (`table-p15-2`, "each arm at the shoulder
  joint 70%"). Same topic, neighbouring table, plausible but wrong: a real retrieval error, not a labelling one.
- **q023** (informed ICICI 3 days after discharge, within how many days must I tell them?): gold is `g.i.1.b.i`
  (notice of claim). The system returns `g.i.1.b.iii` (the 30-day claim *documents* deadline) or `f.i.4` (complete
  discharge). The word "discharge" in the question pulls in clauses about discharge. Sibling-clause confusion.
- **q089** (order in which ICICI uses base sum insured, reset benefit, loyalty bonuses ...): gold is `g.i#2` (claim
  administration, the payment order). The system returns `d.7 Reset Benefit`, because the question lists benefit
  names and that clause defines one of them. The answer lives in a chunk that does not use those words as headings.
- **q094** (my brother is a qualified surgeon, will doctor fee be paid if he operates?): the only miss left after
  reranking, and a miss for *every* row. Gold needs two chunks from two documents: Niva `5.2.5` (unrecognised
  physician) and ICICI `c.ii#2` (definition of Medical Practitioner, which excludes close relatives). The question
  uses "saga bhai" and never says "relative" or "immediate family", names no insurer, and asks about "operation" and
  "doctor fee", so hybrid returns surgery and treatment clauses and the reranker ranks ICICI `d.1 Inpatient
  Treatment` first. The pool does contain a gold chunk (ceiling 1.00), so the reranker moved it out of the top 10.
  This is the kind of failure a Hinglish query rewrite ("saga bhai" -> "brother, immediate family member") could fix;
  it is on the Next list. It is also a two-document question typed `definition`; a `comparison` label would fit better.

Patterns: (1) keyword search is fooled by short chunks that repeat the brand; (2) dense search is fooled by
neighbouring clauses on the same topic; (3) the reranker fixes most of both because it reads question and clause
together; (4) what remains needs either rewriting the question or retrieving per insurer.

## Step 2: answer generation with citations and abstention (v1 run, see Run 8)

**What it is.** The retrieval pipeline (Run 6 decision) hands the top 5 chunks to an LLM, which must answer only from them,
cite the excerpt numbers it used, and abstain when the policy text does not contain the answer. The 10 trap questions
(claim settlement ratio, hospital lists, "which insurer is best") exist to test exactly this.

```
build_contexts.py (needs the two models; run once)        generate_answers.py (only API calls; re-runnable)
 question -> BM25 + BGE-M3 -> RRF -> rerank20 -> top 5      for each saved question:
 saved with the gold chunks (for the oracle row)             prompt = rules + numbered excerpts [1]..[5] + question
 -> data/eval/contexts/<name>.jsonl                          LLM -> {"abstain": bool, "answer": "... [2]", "citations": [2]}
                                                             code checks the citations, saves reply + checks
```

**Design choices, each with the alternative we did not take.**

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Citation style | Excerpts numbered 1..5, the model cites `[n]`; code maps back to chunk ids | The model writes chunk ids like `nb-reassure30-pw:2.1.15` | Long ids get mis-copied; a number outside 1..5 is trivially detectable as invented |
| Reply format | One JSON object (`abstain`, `answer`, `citations`), parsed defensively, failures counted not hidden | Free text with a regex for "I don't know" | Abstention must be a field we can count, not a phrase we have to guess |
| Answer language | Same as the question (English, or simple Hinglish in Roman letters) | Always English | The product is a Hinglish assistant. Cost: judging Hinglish answers is harder (judge step) |
| Abstention | Model decides, prompt lists what a policy wording never contains | A retrieval-score threshold ("abstain if top score < t") | A threshold needs tuning on dev and the reranker score is not calibrated across questions; kept as a later comparison row |
| Contexts | Saved to a file, generation reads the file | Retrieve and generate in one process | Prompt variants are compared on identical inputs; the two big models never share memory with API calls |
| Provider code | Standard library (`urllib`), shared retry/backoff with the rewriter | Official SDKs (`google-genai`, `anthropic`) | No installs possible in the build environment; SDKs are the better choice in a deployed service (streaming, typed errors) |

**Two conditions, run side by side.** `--context retrieved` is the real product. `--context gold` gives the model the
human-marked gold chunks (trap questions still get retrieved chunks): an upper bound. If `gold` is good and `retrieved`
is worse, retrieval is the bottleneck; if both are bad, the prompt or model is.

**What is scored without a judge (deterministic):** abstain rate on trap questions (want 1.00); false-abstain rate on
answerable questions, split by whether the gold chunk was shown (want 0.00); replies that were not valid JSON; answers with
no citation; invented citation numbers; whether the cited excerpts include the gold chunk (and all gold chunks, for
multi-clause questions). **Not scored yet:** whether the answer text is right and faithful; that needs the calibrated judge
(next step). Until then `--show 10 --golden ...` prints answers beside the reference answers to read by eye.

**Fairness rules** (same as the rewrite experiment): prompt versioned (`PROMPT_ID`) and written before any answer was seen;
it contains no golden-set question; the model sees no gold ids, reference answers or question types; temperature 0; no
default model; dev only; if the prompt is edited after seeing dev answers, that is a new version and is reported as such.
**Hypotheses, fixed first:** H1 `gold` context beats `retrieved` on correct citations; H2 false abstention is the main
failure of a careful prompt (the model says "not in the policy" when the clause is there, e.g. answers needing two
clauses); H3 trap questions are abstained on at least 9 of 10 (dev has fewer; the count is printed). Multi-insurer
comparison questions (11) are expected to be the weakest, because top-5 often holds only one insurer.

**Run it:**
```
python src/rag/build_contexts.py --chunks data/processed/nb-reassure30-pw.chunks.jsonl data/processed/icici-chi-pw.chunks.jsonl \
  --golden data/eval/golden_set.jsonl --split dev --verified-only --out data/eval/contexts/dev_top5.jsonl
export GEMINI_API_KEY=...
python src/rag/generate_answers.py --contexts data/eval/contexts/dev_top5.jsonl --provider gemini --model <exact id> \
  --context retrieved --out data/eval/answers/dev_v1_retrieved.jsonl --show 10 --golden data/eval/golden_set.jsonl
python src/rag/generate_answers.py --contexts data/eval/contexts/dev_top5.jsonl --provider gemini --model <same id> \
  --context gold --out data/eval/answers/dev_v1_gold.jsonl
```
Tested here: prompt contents, reply parsing (fenced JSON, extra text, invented/odd citations, non-JSON), scoring logic,
resume, refusals, the context builder end to end with test doubles. **Not tested here:** live Gemini/Anthropic calls, and
the real BGE-M3 / reranker inside `build_contexts.py` (same classes as the harness, but not run in this build environment).

### Run 8: answer generation v1 (dev, 84 questions: 77 answerable, 7 trap; `gemini-3.5-flash-lite`, prompt `72a9695b`)

Run with the smaller model because `gemini-3.6-flash` hit the rate limit; numbers describe this model only.

| | retrieved top-5 | gold chunks |
|---|---|---|
| abstained on trap questions (want 1.00) | 7 of 7 | 7 of 7 |
| abstained on answerable questions (want 0.00) | 2 of 77 | 2 of 77 |
| replies cut off (not valid JSON) | 7 of 84 | 8 of 84 |
| cited at least one gold chunk | 0.89 | 0.89 |
| cited all gold chunks | 0.69 | 0.72 |
| gold chunk was in the context | 0.99 | 1.00 |

What it shows (simple version):
- **Cut-off replies were a code problem, not a prompt problem.** All 7 stopped mid-JSON (one at `{"abst`). The output limit
  of 2048 tokens includes the model's hidden "thinking" tokens, so long Hinglish answers ran out of room. Fixed in code: limit
  8192, and a reply that hits the limit is now an error (never scored as an answer). `--retry-failed` redoes only those
  questions with the same model, prompt and contexts. The prompt did not change (`PROMPT_ID` is the same). The citation
  numbers above are understated until the cut-off replies are redone, because a cut-off reply counts as "no citation".
- **Retrieval is not what limits generation right now.** Gold chunks instead of retrieved ones changes almost nothing
  (hypothesis H1, that gold would be clearly better, is not supported).
- **Trap questions: 7 of 7**, but with only 7 the true rate could still be about 0.6. Not "solved".
- **Real failures, both with the right chunk in front of the model:** q014 (BMI exclusion: the clause is written as an
  exclusion with conditions, the model said "not in the policy") and q097 (a three-part comparison, same). Both are
  over-cautious abstentions by a small model. Whether a bigger model fixes them is a model comparison, not a prompt edit.
- **q094** (abstained) is a retrieval miss: the gold chunk was not shown.
- **"Cited all gold chunks" is a harsh metric.** Most misses are multi-clause questions where the model cited one of
  two or three chunks, often sibling pieces of one clause (`#1`, `#2`), and q001 cited a different clause (6.1.17) that
  states the same 15 days. The citation is valid, the label just names another chunk. Whether the *answer* is complete
  and correct is for the judge (next step), not this metric.

### Updated Run 8 numbers (after redoing the cut-off replies; same prompt `72a9695b`, same model)

| | retrieved top-5 | gold chunks |
|---|---|---|
| replies not valid JSON | 0 of 84 | 0 of 84 |
| cited at least one gold chunk | 0.99 | 1.00 |
| cited all gold chunks | 0.75 | 0.83 |
| abstained on trap / false abstains | 7 of 7 / 2 of 77 | 7 of 7 / 2 of 77 |

(The earlier 0.89 was an undercount caused by cut-off replies. One reply, q100, stopped early for a reason other than the
token limit; the script now saves the provider's stop reason and re-asks when a reply is not valid JSON, up to 2 extra times.)

### Run 9: answer quality, dev, judged (`gemini-3.5-flash-lite` answers, judge `openai/gpt-oss-120b` prompt `0b4b8425`, answer prompt `72a9695b`)

Same model, same prompt, same 84 questions (77 answerable, 7 trap). The only difference is the excerpts the model was shown:
`retrieved` = the top 5 from our pipeline (the real product); `gold` = the chunks a human marked as the right ones (the best case,
perfect retrieval). The gap between the two is the cost of imperfect retrieval.

| | retrieved | gold |
|---|---|---|
| answerable, graded correct | 65/77 = 0.84 (0.75-0.91) | 68/77 = 0.88 (0.79-0.94) |
| answerable, correct or partial | 73/77 = 0.95 | 72/77 = 0.94 |
| the 12 / 9 that are not correct | 8 partial, 2 wrong, 2 false abstain | 4 partial, 3 wrong, 2 false abstain |
| faithful (of answers given) | 70/75 = 0.93 | 71/75 = 0.95 |
| trap questions abstained | 7/7 | 7/7 |
| English / Hinglish correct | 31/35 / 34/42 | 30/35 / 38/42 |
| lookup / table / definition | 39/42 / 10/12 / 4/7 | 39/42 / 11/12 / 7/7 |
| comparison / cross_clause | 6/8 / 6/8 | 5/8 / 6/8 |

What it shows (simple version):
- **Retrieval is not what limits answer quality.** Perfect retrieval gains 3 questions of 77 (0.84 -> 0.88), well inside the
  noise (the ranges overlap almost entirely). Pre-registered H1 (gold clearly better) is not supported.
- **Pre-registered H2 (false abstention is the main failure) is not supported either:** both runs have 2 false abstains of 77.
  The main shortfall is `partial` answers, correct but incomplete (8 retrieved, 4 gold), partly the judge's strictness
  (known quirk 1).
- **H3 (trap questions abstained):** 7/7 on dev. With 7 questions the true rate could still be about 0.65, so not "solved"; the
  remaining 3 trap questions are in test.
- **Subgroup differences are noise.** Groups hold 7 to 42 questions, so ranges are wide (comparison 0.41-0.93). English
  versus Hinglish flips direction between the runs. The only difference worth a look is `definition` under retrieved (4/7
  against 7/7): three questions.
- The judge is stricter than a human (known quirk 1), so "correct" is a lower bound; "correct or partial" is the upper view.

**A daily limit on the free judge tier:** Groq allows 200,000 tokens per day for this model; one pass over 75 answers uses about
150,000, so one full pass a day. The script stops with "run the same command again to resume" and loses nothing.

## Judge: is the answer actually right? (v1 calibrated and accepted)

Automatic checks say whether the model cited the right chunk, not whether the answer is correct. A second LLM (the judge)
grades each answer, but we only trust it after it agrees with a human.

```
make_label_sheet.py  ->  30 answers in a CSV  ->  YOU fill human_correct / human_faithful
judge_answers.py --labels  ->  judge grades the same 30  ->  agreement with you  ->  accept or reject the judge
judge_answers.py (no --labels) -> grade all answered questions
```

**How to label (rules for you).** For each row read the question, the reference answer, the model's answer and the cited excerpts.
- `human_correct`: `correct` = same key facts as the reference (numbers, days, amounts, conditions, yes/no), nothing contradicting it;
  `partial` = some key facts but an important part is missing or one significant detail is wrong; `wrong` = contradicts, misses the key
  fact, or answers another question.
- `human_faithful`: `yes` only if every claim in the answer is supported by the cited excerpts shown in the sheet (your own knowledge
  of insurance does not count); otherwise `no`. Put anything odd in `notes`.
- Label what is written, not what you think the model meant. Do not open the judge's output before you finish.

**What is and is not judged.** Answered questions with a gold chunk: the judge. Abstaining on an answerable question counts as wrong and
abstaining on a trap question as right, both by code. Answering a trap question counts as wrong, by code.

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Who grades | A different model from the answerer, ideally another vendor | The same model | A model tends to favour its own style and mistakes; independence is cheap here |
| Scale | correct / partial / wrong, plus a separate yes/no for faithfulness | One 1-10 score | Coarse labels are easier to agree on and to explain; faithfulness is a different failure (invented claims) from correctness (missing facts) |
| What the judge sees | Question, reference answer, answer, the CITED excerpts only | All five retrieved excerpts | Faithfulness is "supported by what it cites"; a claim backed only by an uncited excerpt is a citation error worth catching |
| Trust | Calibrate on 30 hand labels first, with a pass rule fixed beforehand | Use the judge because it sounds sensible | Without a human check the judge could be consistently wrong and we would never know |

**What the labels showed, and the check added because of it.** The 30 hand labels came back 29 `correct` + `yes` and 1 `partial`
(q072: the answer did not give the wellness-point conversion rate). That is good news about the answers, but it makes the
calibration easy to pass for the wrong reason: a judge that stamps everything "correct" would agree with 29 of 30, and kappa
is uninformative when nearly all labels are one class. So the judge must also pass **negative controls** (`--controls`), built from
the labelled answers and known to be bad by construction, so they need no human label:

| Control | How it is made | The judge must |
|---|---|---|
| swap | answer (and its excerpts) from a different question | not grade it "correct" (at least 90%) |
| number | a number that also appears in the reference is changed (15 -> 22) | not grade it "correct", and flag it unfaithful (at least 80% each) |
| claim | one unsupported sentence appended ("...with no waiting period") | flag it unfaithful (at least 80%) |

These thresholds were fixed before the judge was run on anything. The judge is accepted only if the agreement rule **and** the
controls pass. The judge prompt itself was not changed after seeing the labels.

**First calibration run on Groq `openai/gpt-oss-120b` (judge prompt `0b4b8425`), and a bug found in my own controls.**
Agreement with the hand labels passed (correctness 25/30 = 0.83, faithfulness 27/30 = 0.90; the judge was never more lenient
than the human, 5 times stricter). Controls: swap 29/30, number-not-correct 17/19, **number-flagged-unfaithful 15/19 (need
16)**, unsupported claim 30/30. Reading the five controls that slipped through showed that four were not real misses: the
number-change builder had altered citation markers (`[2]` -> `[9]`) and a plan version (`3.0` -> `10.0`), which are not facts, so
nothing false had been stated. That is a bug in the control, not in the judge. It was fixed after seeing the results, and
that must be stated next to any number: the builder now changes only a number that is a stated fact (not inside `[...]`, not
part of a decimal or version, present in both the reference and the cited excerpts), and the control ids carry a hash so old
and new controls are never mixed. The judge prompt was not changed. The fifth slipped control (a swapped answer about
ICICI's 30-day free look graded correct for a Niva Bupa question, because the facts match) is a genuine, small miss: the judge
does not check the insurer.
The disagreement reasons also show where the judge is stricter than the human: q007 asked about a small town and the answer gave the
small-town rule, but the reference also lists the large-town rule, so the judge said "partial". Two disagreements may be human
errors: q066 (the judge says the answer gave the wrong zone for Noida, contradicting the excerpt) is to be re-read by the
labeller; if a label changes, both the original and revised labels are reported.

**Calibration result: judge v1 accepted** (Groq `openai/gpt-oss-120b`, prompt `0b4b8425`, 30 hand-labelled answers).
After the control builder was fixed, with q066 relabelled (see below):

| Check | Result | Needed |
|---|---|---|
| agreement on correctness | 26/30 = 0.87 (95% range 0.70-0.95), kappa 0.44 | 0.80 |
| agreement on faithfulness | 28/30 = 0.93 (0.79-0.98), kappa 0.47 | 0.85 |
| judge more lenient minus more strict | 0 minus 4 | at most 3 |
| swap controls not graded correct | 29/30 | 0.90 |
| number-change not graded correct / flagged unfaithful | 15/15 / 15/15 | 0.80 each |
| unsupported claim flagged unfaithful | 30/30 | 0.80 |

Honest footnotes: (1) q066 was relabelled from `correct`/`yes` to `partial`/`no` after the judge pointed out the answer
said "Noida Zone 6" where the excerpt says Zone 2, a checkable factual error. The original labels were overwritten and not
kept, but the first run on the original labels is on record above: correctness 25/30 = 0.83 and faithfulness 27/30 = 0.90, which
also met the agreement thresholds. (2) The controls were fixed after seeing their first results (see the previous paragraph). (3) 15
number controls instead of 19, because the stricter builder found fewer real fact numbers. (4) 30 labels is a small
sample and nearly all one class, so the ranges above are wide.

**Known quirks of this judge, stated next to every number it produces.**
1. It grades against the whole reference, so it can mark an answer `partial` for leaving out a fact the question did not
   ask for (q007: a small-town question answered correctly, but the reference also gives the large-town rule). It is
   stricter than a human, never more lenient (0 of 30), so its "correct" rate is a lower bound.
2. It sees only the cited excerpts, so "the excerpts do not mention X" sentences are flagged unfaithful (q052, q105).
3. It does not check that the answer is about the right insurer when the facts happen to match (one swap control, q003).
If the judge is later changed to fix these (for example showing it all five excerpts), that is prompt v2 and needs fresh
labels, because these 30 would then have been used to tune it.

**Judge model, free-tier option that fits in one session: Groq `openai/gpt-oss-120b`** (`--provider groq`, key `GROQ_API_KEY`).
OpenRouter's free tier allows 50 requests per day (about 3 days for the calibration run). Groq's free tier is listed at about 1,000
requests per day per model but only about 8,000 tokens per minute for this model, so the run is limited by tokens, not requests:
use `--pause 12` (roughly 5 calls a minute, about 20 to 25 minutes for 100 calls). gpt-oss-120b is OpenAI's open-weight model,
so it is a different vendor from the Gemini answerer. Limits come from a third-party summary of Groq's documentation, not
tested live. Same-vendor fallback (weaker independence, must be stated next to results): a larger Gemini model than the answerer.

**Judge model: `nvidia/nemotron-3-ultra-550b-a55b` via OpenRouter** (`--provider openrouter`, key `OPENROUTER_API_KEY`).
Chosen because it is a different vendor from the answerer (Google), a large reasoning model, and has a free variant. Things to
know: (1) the free variant logs prompts for NVIDIA (fine here: public policy text only); (2) free limits are 20 requests per
minute and 50 per day unless at least about 10 credits have been bought (then 1,000 per day), and the calibration run needs
roughly 100 calls, so use `--pause 4` and expect to resume over two days, or buy credits; (3) it is a reasoning model, so give
it a large `--max-tokens` (16000) or replies get cut off; (4) pin the dated variant if the page lists one, so the judge cannot
change under us. Limits were read from OpenRouter's documentation; not tested live here.

**Rule fixed before any label existed:** use the judge on the full set only if exact agreement on `correct` is at least 0.80, on
`faithful` at least 0.85, and the judge is not more lenient than you on net by more than 3 answers. The agreement range (Wilson 95%)
is printed; with 30 labels it is wide, so it is evidence and not proof. If it fails, the judge prompt is changed as a new version
and re-checked on fresh labels, because these 30 will then have been used to tune it.

```
python src/rag/make_label_sheet.py --answers data/eval/answers/dev_v1_retrieved.jsonl --contexts data/eval/contexts/dev_top5.jsonl \
  --golden data/eval/golden_set.jsonl --n 30 --out data/eval/labels/dev_v1_to_label.csv
# fill in the CSV, then:
export ANTHROPIC_API_KEY=...     # or GEMINI_API_KEY with a different Gemini model than the answerer
python src/rag/judge_answers.py --answers data/eval/answers/dev_v1_retrieved.jsonl --contexts data/eval/contexts/dev_top5.jsonl \
  --golden data/eval/golden_set.jsonl --provider anthropic --model <judge model id> \
  --labels data/eval/labels/dev_v1_to_label.csv --controls --max-tokens 16000 --pause 4 \
  --out data/eval/judge/dev_v1_retrieved_calib.jsonl
```
Tested here: selection (deterministic, stratified, never overwrites your sheet), judge prompt and parser, agreement maths
(kappa, ranges, the pass rule), refusal when judge = answerer, resume. Not tested here: live judge calls.

## Raw-PDF baseline: what "naive RAG" scores (Run 10)

**What it is.** The simplest RAG a tutorial would build: extract the PDF text page by page, cut it into 512-token windows (10%
overlap), embed, search. No clause structure, no breadcrumbs, no table handling. The existing `fixed512` rows already show what
clause-aware chunking is worth on the *same cleaned text*; the new `raw512` rows also include what our PDF cleaning is worth.

**How it is scored fairly.** The gold labels name our clause chunks, but raw windows have different boundaries and slightly
different characters (page headers, broken lines). So a raw window counts as covering a gold clause when they share enough
5-word runs: shared >= 50% of the smaller of the two. That is the same 50% rule `fixed512` uses, measured on words instead of
character positions. The run prints, for each document, how many clause chunks any window covers and how much of each chunk's text
is found in the raw text. If either is low (under 90% / 80%) the row is penalised for extraction differences and not only for
chunking, and the printed line says so.

Extraction uses the first library installed of `pypdf`, `pdfplumber`, `PyMuPDF` (the name is printed; different libraries give
different text, so quote it with the numbers).

**Hypotheses, fixed before running.** H1: every `raw512` row is at or below its `fixed512` row (extra noise cannot help).
H2: the best raw row (`raw512+hybrid+rerank20`) is still clearly below `clause(ctx)+hybrid+rerank20` on hit@1 and MRR.
H3: the typical naive row (`raw512+dense`) is far below the pipeline we ship. "Clearly" = paired range excludes 0
(`compare_rows.py`). Dev split only.

```
python src/eval/retrieval_eval.py --chunks data/processed/nb-reassure30-pw.chunks.jsonl data/processed/icici-chi-pw.chunks.jsonl \
  --golden data/eval/golden_set.jsonl --split dev --verified-only --sets clause raw --retrievers bm25 dense hybrid \
  --rerank 20 --embed-field embed_text --out results/baseline_raw_dev.csv --per-question results/perq_baseline_raw_dev.jsonl
python src/eval/compare_rows.py --perq results/perq_baseline_raw_dev.jsonl --baseline "raw512+dense"
```
(`--embed-field embed_text` applies to the clause rows; raw rows always embed the plain window text. PDFs are found through
`data/raw/sources.csv` and `--pdf-root`.) Tested here with a hand-made PDF and stubs; not yet run on the real PDFs.

### Run 10: raw-PDF baseline results (dev, 77 questions, PyMuPDF text, 129 windows of 512 tokens, `retrieval_eval r10`)

The raw text covers 183/194 (ICICI) and 222/238 (Niva Bupa) clause chunks, and 91% of each chunk's 5-word runs are found in it, so
extraction is close enough for a fair comparison. About 7% of clause chunks are never covered by any window, which caps the raw
rows slightly (raw pool ceiling: any-gold 0.94, all-gold 0.82, against 1.00 / 0.94 for clause chunks).

| Row | hit@1 | hit@5 | full@5 | MRR | tokens in the top 5 | ms/q |
|---|---|---|---|---|---|---|
| raw512 + dense (the typical naive RAG) | 0.38 [0.27-0.49] | 0.62 [0.52-0.73] | 0.47 [0.36-0.58] | 0.49 [0.40-0.59] | 512 | 40 |
| raw512 + BM25 | 0.45 [0.35-0.57] | 0.78 [0.69-0.87] | 0.64 [0.53-0.74] | 0.58 [0.49-0.67] | 511 | 0 |
| raw512 + hybrid | 0.49 [0.38-0.61] | 0.77 [0.68-0.86] | 0.58 [0.48-0.69] | 0.61 [0.52-0.70] | 512 | 40 |
| raw512 + hybrid + rerank20 | 0.61 [0.51-0.71] | 0.84 [0.77-0.92] | 0.65 [0.55-0.75] | 0.69 [0.60-0.78] | 512 | 5347 |
| **clause(ctx) + hybrid + rerank20 (ours)** | **0.83 [0.74-0.91]** | **0.99 [0.96-1.00]** | **0.87 [0.79-0.94]** | **0.90 [0.84-0.95]** | 191 | 3234 |

Paired against `raw512 + dense` (same questions, `compare_rows.py`): ours is better on all four metrics (hit@1 +0.455
[+0.325, +0.571], 37 questions only ours against 2; hit@5 +0.364 [+0.260, +0.468], 28 against 0). `clause(ctx)+hybrid` also beats it on all
four. The 95% ranges of the best raw row and of our pipeline do not overlap on any of the four metrics.

What it shows (simple version):
- **H3 supported:** the usual naive setup finds the right clause first 38% of the time; ours 83%, with one third of the text.
- **H2 supported:** even the best raw row (hybrid + rerank) is clearly below ours: hit@1 0.61 vs 0.83, MRR 0.69 vs 0.90.
- **H1 (raw at or below fixed512): see Run 10b below.** This first run did not contain `fixed512`.
- **BM25 does not care about our chunking:** raw512+BM25 (hit@1 0.45, hit@5 0.78, MRR 0.58) matches clause(ctx)+BM25 (0.45, 0.77, 0.58). Keyword
  counting works the same on a big window. Clause chunks pay off for dense search (a 512-token window blurs several topics into one
  vector) and for the reranker.
- **Tables are where raw text hurts most:** `table` questions, raw hybrid+rerank hit@1 0.42 vs 0.92 for ours (12 questions, so a lead, not proof). It fits
  the table extraction in `src/ingest/tables.py` earning its keep, but Run 10b below adds fixed512 to separate "tables extracted well" from "smaller
  chunks".
- **Cost:** raw windows are 512 tokens each, about 2.7x the text per chunk, and reranking them is slower (5.3 s vs 3.2 s per query on the laptop).
- This changes no decision. It is the "naive RAG vs ours" row, and it is the first evidence for the ingestion work.

### Run 10b: `--sets clause fixed raw` (dev, 77 questions) settles H1

| Row (hit@1 / hit@5 / MRR) | raw512 (PDF text, 512-token windows) | fixed512 (our cleaned text, 512-token windows) |
|---|---|---|
| bm25 | 0.45 / 0.78 / 0.58 | 0.51 / 0.77 / 0.62 |
| dense | 0.38 / 0.62 / 0.49 | 0.36 / 0.66 / 0.49 |
| hybrid | 0.49 / 0.77 / 0.61 | 0.48 / 0.74 / 0.61 |
| hybrid + rerank20 | 0.61 / 0.84 / 0.69 | 0.58 / 0.84 / 0.70 |

Ours (clause + ctx, hybrid + rerank20) stays at 0.83 / 0.99 / 0.90. Pool-20 ceilings (hit / recall): clause 1.00 / 0.94, fixed512 0.96 / 0.86, raw512 0.94 / 0.82.

- **H1 is not supported.** Raw is not worse than fixed512: differences are at most 0.06 and go both ways. Cleaning the PDF text
  (headers, footers, tables) gives no measurable retrieval gain when the chunk shape is the same.
- **So the whole gap to ours comes from clause structure plus the `(ctx)` breadcrumb**, not from text cleaning. That is a useful
  correction to my own earlier story that extraction work was a main driver of retrieval.
- **Tables are a lead, not a result.** On `table` questions (n = 12) fixed512+hybrid+rerank20 gets hit@1 0.67 / hit@5 0.92 vs raw 0.42 / 0.75.
  That points the other way from the overall result (table extraction may help), but n = 12 is too small to claim it. Paired check:
  `python src/eval/compare_rows.py --perq results/perq_baseline_raw_dev.jsonl --baseline "raw512+hybrid+rerank20" --where type=table`.
- Decision unchanged. Extraction stays (it is needed for the generator to read tables), but we do not claim it improves retrieval overall.

## Run 11: golden set v6 on dev (285 questions with gold), then v1 answers

Frozen pipeline, nothing re-tuned (`results/dev_v6_frozen.csv`, `retrieval_eval r10`). Golden set sha256 `c5a56b0c...1838`.

**Retrieval** (hit@1 / hit@5 / MRR):

| Group | n | clause(ctx)+hybrid+rerank20 (ours) | raw512+hybrid+rerank20 (best raw) |
|---|---|---|---|
| old 77 dev (earlier headline) | 77 | 0.83 / 0.99 / 0.90 | 0.61 / 0.84 / 0.69 |
| all dev | 285 | **0.61 / 0.83 / 0.70** | 0.41 / 0.76 / 0.56 |
| forum questions only | 208 | 0.53 / 0.77 / 0.63 | 0.34 / 0.73 / 0.51 |
| claude / gemini / user drafts | 30 / 37 / 10 | 0.63 / 1.00 / 0.80 hit@1 | 0.37 / 0.78 / 0.70 hit@1 |

- The old headline (0.83 / 0.99 / 0.90) was measured on the questions we tuned on and was optimistic. The honest dev number is 0.61 / 0.83 / 0.70.
- **The lead over raw-PDF chunking holds:** paired, hit@1 +0.20 [+0.13, +0.26], hit@5 +0.07 [+0.02, +0.12], full@5 +0.12 [+0.06, +0.18], MRR +0.15 [+0.10, +0.20] (old set: about +0.22 hit@1). Both pipelines fell by about 20 points: the forum questions are harder, not our pipeline worse relative to the baseline.
- Pool-20 ceiling: any-gold 0.90, all-gold 0.56 (was 1.00 / 0.94). 203 of 285 questions need 2+ chunks; full@5 there is 0.29.
- Rerank still helps clause chunks (hit@1 0.45 -> 0.61) and does nothing for raw windows (0.41 -> 0.41). Partial questions are the hardest (hit@1 0.28, hit@5 0.60).

**Answers, prompt v1, `gemini-3.5-flash-lite`** (dev, 339 questions: 260 answerable, 25 partial, 54 trap):

| | retrieved | gold context (oracle) |
|---|---|---|
| abstained on trap questions (want 1.00) | 0.96 | 0.96 |
| abstained on answerable questions (want 0.00) | **0.40** | **0.33** |
| abstained on partial questions | 0.92 | 0.92 |
| cited a gold chunk when answering / cited all | 0.96 / 0.61 | 0.99 / 0.74 |

- On the old 77 questions the model falsely abstained twice; now a third of answerable questions get an abstain **even with the gold chunks shown**, so retrieval is not the cause (it accounts for about 39 questions, 15%, where gold was not in the top 5 and the model rightly abstained 92% of the time).
- The abstains sit almost entirely in the forum questions: forum 85 of 183 answerable (gold run) vs 2 of 90 for the other authors (`dev_v6_gold`).
- Reading 12 of them against their references: 5 have a clear answer in the gold chunk (e.g. an animal-bite vaccination cover, a visa-rejection exclusion, a 24-month specified-disease list), so the model is wrong; 7 have hedged references ("the wording sets no notice period...") that are really partial questions labelled answerable. Both problems exist.

### Prompt v2: pre-registered before it was run

v2 rewrites only rule 3: answer when an excerpt states a rule that applies (informal, long or misspelled questions are not a reason to abstain; an exclusion is an answer);
if only part is supported, give that part and say what is not stated; abstain only if no excerpt says anything relevant. Same model, temperature, contexts, golden set.

- Must hold, both contexts: trap abstain >= 0.90; parse failures <= 0.01; answers with no citation <= 0.02; invented citations no higher than v1 + 0.01.
- Counts as an improvement: false abstain on answerable (gold context) from 0.33 to <= 0.20; abstain on partial from 0.92 to <= 0.40.
- If trap abstain falls below 0.90, v2 is rejected as a trade-off and both rows are reported.
- Whatever flips from abstain to answer is checked for invented content with the number-grounding check on all of them and the judge on a sample.
- v1 stays the baseline row. Run: `generate_answers.py --prompt v2` with a new `--out`.

## Number-grounding check (cheap faithfulness guard)

`src/rag/grounding.py`, run with `src/rag/check_grounding.py --answers ... --contexts ... --golden ... [--judge FILE] [--against cited|shown]`.

**What it does.** For each answered question it lists every figure in the answer (amounts, days, months, percentages, clause numbers) and checks each one
exists in the excerpts the answer cited (or all five shown, with `--against shown`). Figures written differently still match:
`15 days` = `fifteen days`, `10,00,000` = `10 lakh`, `36 months` = `3 years`, `3rd` = `third`, `Rs.10,000` = `10,000`, `2%` = `two percent`.
Ignored: citation markers `[n]`, plan names such as "ReAssure 3.0", codes glued to letters, "one/first/second", numbers already in the question.

**Why.** It costs nothing, needs no API, and runs on every answer. The LLM judge is limited to about one pass a day on the free tier.

**Limit (important).** It checks that a number *exists* in the text, not that it is attached to the right thing. A wrong pairing passes
(test `test_known_limit_it_checks_existence_not_pairing`).

**Validation on the dev answers** (the older answer files, before the retry, so 68 and 67 answers rather than 75):

| Run | Answers checked | Flagged |
|---|---|---|
| retrieved, against cited | 68 | 1 (q056: `6501`) |
| gold, against cited | 67 | 0 |
| retrieved, against shown | 68 | 1 (q056) |

- **q056 looks like a real invented figure.** The answer says a total of "6501 – 7500" gives a 10% discount; the cited table has the band "6001 – 7500 | 20% | 10%", with no 6501.
- **q066 is NOT caught.** The answer put Noida in "Zone 6", which is wrong, but the excerpt contains "(f) Zone 6: Rest Of Andhra Pradesh, ...", so the number exists. I had said earlier the check would probably catch it; that was wrong.
- **q018 was a false alarm** (`Rs.10,000` was not read as a number). Fixed in the pattern; this fix was made after seeing the result.
- Use: a flag means "read this answer", not "this answer is wrong". Not yet used as a gate anywhere.

## Golden set v6 (frozen): 467 questions

- **Source:** the original 115 questions (`author` = claude_draft, gemini_draft, user_draft; human-verified earlier) plus 352 forum questions (`author` = forum_draft).
  The author checked every one of the 352 forum rows by hand (2026-12-17), so all 467 are `verified_by_human = TRUE`. Because the two groups were built differently,
  results are still reported per `author` group (original vs forum): the forum group is the first test of the dev-tuned settings on questions they never saw.
- **Splits:** dev 339, test 128. **Types (v7):** lookup 159, cross_clause 66, no_answer 71, table 47, comparison 41, partial 48, definition 35. Language: en 229, hinglish 238.
- **Pending questions** (other insurers, regulations; no gold yet) live in `golden_pending.csv`, outside this file, until documents for them are added.
- **Freeze:** `python src/eval/freeze_golden.py --csv data/eval/golden_set.csv --out data/eval/golden_set.jsonl` writes the jsonl and `.meta.json` with the CSV's sha256
  (`2dcea2c3...2ac0` for v7; v6 was `c5a56b0c...1838`). Quote it next to any result.
- **Audit:** `src/eval/audit_golden.py` (see "Golden set v5 audit"). Fixes made at v5: q349 and q234 gold, q148 wording, q399 / q427 type, 3 insurer labels
  (q480, q482, q484 -> both). q092, q101 and q116 are back in the set, now with their own references.

### v7: 11 questions relabelled `partial` (2026-12-19)

**Rule, applied to the reference text only:** a question is `partial` when its own reference answer says a part of what was asked is not stated in the wordings
(e.g. "the wording doesn't say how long the extra premium is paid"). It stays `lookup` etc. when the reference answers the question and only adds a side caveat,
or when the answer *is* an absence ("neither wording lists any downside", "Niva's wording mentions no zone co-payment").
All 38 non-partial answerable rows whose reference contains hedging words were read; 11 were relabelled and the reference rewritten in the partial style
("Partial. ... Model must say the wording does not state ..."): q249, q134, q151, q363, q373, q235, q295, q324, q332, q339, q346 (9 dev, 2 test).
27 were kept (for example q123, q135, q142, q294, q304, q343).
**Why this is not label-fitting:** I had already seen the v1 model abstain on q134, q249, q123 and q135. The rule was applied to the reference text, and q123 and q135 were kept
even though the model abstained on them. The 11 changes were made before any prompt-v2 run. Only the `type` and the reference text changed; gold chunks did not.
After a label-only change, `src/rag/sync_types.py` copies the new types into saved contexts files without re-running retrieval.

### The `partial` type (partly answerable questions)

A `partial` question is one where the wordings answer only part, or only the general rule; the reference answer states what is supported and what is not
("Partial. ... Model must say ..."). It has gold chunks. Decision, written before any run:

- **Right** = the answer gives the supported part from the excerpts and says what the excerpts do not cover.
- **Wrong** = a flat abstain (nothing useful given), or a confident answer that ignores the gap, or an invented figure.
- **Scoring:** partial questions are kept out of the headline numbers ("answerable", "trap"). They get their own lines: how often the model abstained (a miss), and, from the judge, how often it was graded correct.
  The old 77 dev questions have no partial rows, so earlier tables are unchanged.
- **Naming clash:** the judge's grade "partial" (an incomplete answer) is not the question type `partial`.
- **Prompt v1** (unchanged) already says "if the excerpts answer only part of the question, answer that part and say what they do not cover" (rule 3), but it opens
  with "if the excerpts do not contain the answer, abstain". Run 11 shows what the model did with that: it abstained on 23 of 25 partial questions.
  (An earlier version of this paragraph wrongly said v1 had no partial rule.)

## Golden set v5 audit (375 forum questions added, 488 labelled in total)

`src/eval/audit_golden.py --golden <csv> --chunks <chunk files> [--flags-out FILE]` runs the mechanical checks: schema, gold chunk ids exist,
answerable rows have gold and no_answer rows have none, insurer label agrees with the gold documents, figures in the reference answer exist in the gold chunks,
reference names an insurer that has no gold chunk, near-duplicate questions, very long questions. Pending rows are counted and skipped.
It cannot say a reference answer is right; a flag means "read this row". Known benign flags: computed figures (`375` = 1500 x 0.25, `35 lakh` = a sum), question echoes.

Result on v5: structure clean (0 unknown chunk ids, 0 insurer/document mismatches, 0 duplicate ids, 0 near-duplicates, the 113 original rows unchanged).
By hand I read about 45 answerable rows against the full gold text and checked every abstain question against the wordings with keyword searches. Details of what was found
are in the reply to the user; fixes needed before test use: q349 and q234 gold incomplete, q483 abstain label wrong (the same risk-loading clause is in ReAssure 3.0, 6.2.2),
q148 "No" overstated, pending rows must be filtered out of every run, and all 375 rows are still `verified_by_human = FALSE`.

## Run 12: prompt v2 vs v1 (dev, 339 questions, gemini-3.5-flash-lite)

Same contexts, same model; only rule 3 of the prompt changed (v1 `72a9695b`, v2 `94e2ce9b`). v1 was re-scored after the v7 relabel,
so its numbers differ slightly from the Run 11 table (gold-context false abstain 0.33 -> 0.32, partial abstain 0.92 -> 0.88).
Counts: 251 answerable, 34 partly answerable, 54 trap.

| measure (want)                          | v1 gold | v2 gold | v1 retrieved | v2 retrieved |
|-----------------------------------------|---------|---------|--------------|--------------|
| trap abstain (high)                     | 0.96    | 0.96    | 0.96         | 0.93         |
| false abstain on answerable (low)       | 0.32    | 0.16    | 0.38         | 0.22         |
| ...when gold was shown                  | 0.32    | 0.16    | 0.29         | 0.14         |
| abstain on partly answerable (low)      | 0.88    | 0.59    | 0.91         | 0.74         |
| invalid JSON                            | 0.00    | 0.00    | 0.01         | 0.00         |
| uncited answers                         | 0.01    | 0.01    | 0.00         | 0.00         |
| invented [n]                            | 0.01    | 0.01    | 0.00         | 0.00         |
| cited a gold chunk                      | 0.99    | 0.99    | 0.96         | 0.92         |
| cited ALL gold chunks                   | 0.74    | 0.67    | 0.61         | 0.51         |
| false abstain, English / Hinglish       | 0.47/0.18 | 0.23/0.09 | 0.53/0.24 | 0.29/0.16 |
| mean ms per answer                      | 5260    | 2600    | 3434         | 2569         |

Against the criteria written before the run:
- trap abstain >= 0.90 in both contexts: met (0.96, 0.93).
- invalid JSON <= 0.01, uncited <= 0.02, invented citations <= v1 + 0.01: met.
- gold-context false abstain <= 0.20: met (0.32 -> 0.16).
- partial abstain <= 0.40: NOT met (0.88 -> 0.59 gold, 0.91 -> 0.74 retrieved). Better, still a miss on about 6 of 10.

Reading: v2 halves false abstains without opening the trap door (retrieved trap abstain 0.96 -> 0.93, about 2 more of 54 answered).
Costs: when the model answers more, it cites fewer of the gold chunks (cite-all 0.74 -> 0.67 gold, 0.61 -> 0.51 retrieved),
and retrieved cite-hit falls 0.96 -> 0.92. Number grounding on v2 answers: retrieved 0 of 204 flagged; gold 2 of 225 (q140 "24 months", q253 "7"), both read by hand:
both are false alarms. q140: the figure is in excerpt [2], which the answer cites inline, but the JSON `citations` field was left empty
(so the check saw no cited text). q253: the model wrote `[1, 7(a)]` and the check read the 7 as a figure; `grounding.py` now treats
`[7(a)]` as a citation marker. Neither is an invented number. None of this says the new answers are *correct*: the judge has not run on v2 yet, and answering
more also means more chances to be wrong. Single run, one small model, so differences of a few points are not established.

Repeat run of v1 on identical input (gold context, a later run): false abstain 0.32 -> 0.23, partial abstain 0.88 -> 0.82, trap 0.96 -> 0.96.
Against the first v1 run it flips 24 abstain->answer and 2 answer->abstain, so run-to-run change at temperature 0 is large AND one-sided
(the provider's behaviour shifted between the two runs), not symmetric noise. The comparison that counts is v2 against the *repeat* v1,
run close in time: gold false abstain 0.23 -> 0.16, partial abstain 0.82 -> 0.59. About 9 of the 16 points of the first table were drift.
Trap flips between runs (q257, q466) are the same kind of noise: those questions get identical input in both contexts.

Flip analysis (v1 -> v2). Gold: answerable 45 to answer / 4 to abstain; partial 10 / 0; trap 0 / 0. Retrieved: answerable 40 / 1;
partial 6 / 0; trap 2 / 0. Read by hand: with the gold chunk shown the new answers are mostly right (q060, q233, q140; 5 of 8 partial flips
give the supported part and name the gap); the wrong ones (q094, a garbled q233) came from the retrieved run. v1 abstained on 92% of
the 37 questions whose gold chunk was not shown (the right behaviour), v2 on 68%. The fair measure is therefore false abstain when the
gold chunk IS shown: 0.29 -> 0.14 retrieved, 0.32 -> 0.16 gold (still to be re-based on the repeat run).

Decision: keep v2 as the generation prompt for now, as an improvement of unknown size until the judge has graded the new answers and the
repeat comparison is done. Partial handling is an open problem (0.59 vs the 0.40 target).

## Several API keys

If `GEMINI_API_KEY2` (up to `...5`) is set next to `GEMINI_API_KEY`, `generate_answers.py` and `judge_answers.py` use the first key
until it hits a rate limit (HTTP 429), then switch to the next and repeat the same call; if every key is limited (often only the per-minute limit, with the day's quota left) it waits 60 s and goes round again, up to 3 rounds, before stopping; with more than one key a 429 is retried
once on the same key instead of four times. The run prints which key is used and the end of the run lists answers per key. Only
the last 5 characters are ever printed or saved (`key` field in each answer line); the keys themselves are never written anywhere.
Same rule for `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`.

## Techniques considered: what we use, what we skip, and why

"Measured" means one of our own ablation rows; "reasoning" means I have not tested it here, so treat it as a plan, not a finding.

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
| Model routing (cheap vs strong model) | Not used yet | Reasoning | One small model already scores 0.84 / 0.95 (correct / correct-or-partial). First run the strong-model row (`gemini-3.6-flash`). If it fixes the failures and they are identifiable (comparison questions, false abstains), test a rule-based router or a "retry with the strong model on abstain" cascade. Traps must still abstain under the strong model: measure that. |
| Observability (traces, cost, latency) | To add at serving | Reasoning | Offline we already save per-question metrics. For serving: one structured log line per request (masked question, retrieved chunk ids and scores, stage timings, tokens, model, prompt id, abstain, citations) into a Postgres table, plus a thumbs up/down column. A hosted tracer (Langfuse, LangSmith, Phoenix) is optional later; I have not checked their current features, so compare them from their docs first. |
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

**Rule for the rest of the project:** every new tool, framework or architecture gets this kind of comparison here before
we adopt it: the options, what each is good at, and why we pick one.

## Stack

Python, PyMuPDF (layout + tables), a small pure-Python BM25 (no external search dependency), BGE-M3 via
sentence-transformers (dense embeddings, cosine), reciprocal rank fusion (k0 = 60, depth 50), `bge-reranker-v2-m3`
cross-encoder.
Planned: Postgres + pgvector, FastAPI, Gemini embeddings as a comparison row, a different judge LLM with pinned model
names. Why plain Python and not a framework: see "Tool choices" below.

## Repo layout

```
data/raw/sources.csv        source documents, UINs, URLs (PDFs not committed)
data/eval/golden_set.*      115 verified questions (CSV for review, JSONL for code)
data/eval/rewrite_review_q001_q045.csv  old vs new wording of the first 45 (for a quick read)
data/eval/archive/          earlier versions of the golden set
src/ingest/                 clause_splitter.py, layout.py, tables.py, peek_*.py (diagnostics)
src/eval/retrieval_eval.py  retrieval ablation harness (BM25, dense, hybrid, scope, rerank)
src/eval/compare_rows.py    confidence intervals and paired row-vs-row comparison from --per-question files
src/eval/rewrite_queries.py LLM query rewrite (English/Hinglish -> plain English), saved to data/eval/rewrites/
src/rag/build_contexts.py   runs the chosen retrieval pipeline once, saves the top-5 chunks per question (incl. trap questions)
src/rag/generate_answers.py answer + citations + abstention from the saved contexts, with deterministic checks
src/rag/make_label_sheet.py 30 answers to label by hand (CSV)
src/rag/judge_answers.py    LLM judge, calibrated against the hand labels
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

## Next

Done: Runs 4-6, misses read, confidence intervals. Decision so far: `(ctx)`, pool 20, hybrid + rerank20; scope is
optional once the reranker is on. Effort: S = under an hour, M = an evening, L = several evenings.

**A. Housekeeping (S)**
1. Done: golden CSV synced (stray words fixed, `wording_checked`, q116 removed).
2. Use a new `--out` / `--misses` name per run (Run 5 overwrote Run 4's CSV).
3. Fix `data/raw/sources.csv` (Reassure 3.0 UIN `NBHHLIP27059V022627`, the CIS row UIN, three regulatory rows without
   URLs); commit code, tests, README and `.gitignore`.

**B. Know how much to trust the numbers, without new questions (S-M)**
4. **Built (re-run needed for dense/hybrid/rerank).** The harness now saves one line per (row, question)
   (`--per-question`) and `compare_rows.py` computes **bootstrap confidence intervals** and **paired comparisons**
   between rows; see "Error bars and paired comparison". With 78 questions a score of 0.92 is only known to about
   +/-0.06, but a paired test on the same questions is much tighter and answers "is rerank20 really better than
   hybrid?" properly. This replaces most of the need for more questions (see next section).
5. Sensitivity rows for RRF `k0` (10 / 60 / 100) and pool size (10 / 20 / 30), to show results do not hinge on defaults.

**C. Fix the failures we understand, with generic methods (M each)**
6. **Hinglish query normalisation** (tested, not shipped; see "Experiment: Hinglish query rewrite"): an LLM rewrites
   the question into plain English before retrieval (one fixed prompt, pinned model name). Not a hand-made word list built from the dev misses. One new row; judge it on the Hinglish
   slice and q094-type questions.
7. **Per-insurer retrieval for multi-document questions**: take the top results from each insurer's document and merge,
   when the question names no insurer. Targets q094, q105 and the comparison slice.
8. Raw-PDF fixed-chunk baseline and a stricter fixed-window hit rule (the fairness fix for the chunking comparison).

**D. The rest of the system (L)**
9. **Generation with clause citations and abstention**: answer model, citations to chunk ids, refuse on the 10 trap
   questions. Metrics: citation accuracy, faithfulness, abstention on traps vs wrongly refusing answerable questions.
10. **LLM judge calibrated on about 30 hand-labelled answers**, with a different model than the answer model.
11. Serving layer (FastAPI, Postgres + pgvector, Docker), caching, latency and cost per query; re-time on an idle machine.

**E. Claims (M)**
12. Final numbers on the untouched test split, once, after the pipeline is frozen.
13. Try a third insurer before saying anything about generalisation.

### Getting more evaluation signal without writing more questions

The golden set is 115 rows (105 with gold, split 77 dev / 28 test). Ways to get more out of it, from cheapest:
1. **Measure the uncertainty instead of shrinking it** (step 4 above). Costs no questions and no author time.
2. **Synthetic questions from chunks, kept as a separate tier.** An LLM drafts questions from random chunks (including
   Hinglish and typo styles); a script checks each is answerable from its chunk. The author verifies only a random
   sample of about 20% to estimate the error rate. Report these in their own table ("synthetic, sample-verified"), never
   merged into the headline hand-verified numbers. Weaker evidence, but cheap, and good for catching big regressions.
3. **Noise variants of existing questions** (typo, spacing, Hindi-script vs Roman spelling). They add no new coverage
   but test robustness. Rule: a variant stays in the same split as its parent, or dev and test leak into each other.
4. **Public question sources** (insurers' own FAQ pages, public forum posts) with the gold clause found by the author.
   Slow, but they are real user wording, which AI drafts are not.
5. Do not tune on the 28 test questions to get more data. They are for the final run only.
For the sizes involved: to know a 0.90 score to +/-0.05 you need about 140 scored questions; to compare two rows on the
same questions you need far fewer, which is why step 4 comes first.

(venv) sain@Sains-MacBook-Air insurance-rag % python src/rag/make_flip_sample.py --contexts data/eval/contexts/dev_v6_top5.jsonl \
  --a data/eval/answers/dev_v6_retrieved.jsonl --b data/eval/answers/dev_v6_retrieved_p2.jsonl \
  --golden data/eval/golden_set.jsonl \
  --out-ids data/eval/judge/flip_ids.txt --out-partial data/eval/judge/partial_to_read.csv
judge list: 40 new answers + 25 baseline = 65 -> data/eval/judge/flip_ids.txt
  of the 40 new answers, gold chunk in context for 31; NOT in context for 9
to read by hand: 9 partly answerable questions -> data/eval/judge/partial_to_read.csv