# Hinglish Health-Insurance RAG: an evaluation-first project

A question-answering system over **public** Indian health-insurance documents (policy wordings and IRDAI regulations),
built so that every component earns its place with a number in an ablation table.
Customers ask in English, Hindi and Hinglish; answers must cite the clause, and the system must refuse when the
document does not say.

> Status: **retrieval stage measured on the dev split.** Ingestion is done. The golden set has grown from 45 to 116
> questions and was made harder (see below). All retrieval rows (BM25, dense, hybrid, insurer scope, reranker) are
> measured on the 78 dev questions with gold (Run 4, plus Run 5 for the breadcrumb ablation); best so far is
> hybrid(ctx) + rerank20 (hit@5 0.99, MRR 0.90). Not yet done: the test split, raw-PDF fixed baseline.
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

## How each row works, step by step

Every row in the results tables is the same pipeline with one part swapped. First the part all rows share, then what
each row does in step B.

```
A RUN (all rows)
|
+-- A. SETUP, once
|     +-- A1. Read golden_set.jsonl. Keep split=dev, verified, has a gold chunk  -> 78 questions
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

- **What they are:** 38 of the 78 dev questions name exactly one insurer. For those, `strip_brand()` makes a second
  version of the question with the brand words removed (shown above). The other 40 name none or both and are searched
  as written.
- **When they are made:** while the program runs, nothing is saved. Step A4 makes them once so BGE-M3 turns them into
  vectors only once; the same function runs again inside the `+scope` rows. They are not new questions and are not in
  the golden set.
- **Why `n` stays 78:** `n` counts questions. A question is still one question whether it is searched with its
  original wording or the stripped copy. "116 distinct questions" in the output is 78 originals + 38 stripped copies
  = the number of texts BGE-M3 has to turn into vectors (the 78 originals are for the rows without `+scope`).
- **Where they are used:** only in the `+scope` rows (bm25, dense, hybrid and both rerank rows: the cross-encoder also
  reads the stripped copy). Rows without `+scope` never see them.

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

### Run 5: does the breadcrumb (`embed_text`) help? Same command with `--embed-field text` (dev, 78 questions)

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

Done: Run 4 (`(ctx)`), Run 5 (`text`), misses read. Decision so far: `(ctx)`, pool 20, hybrid + rerank20; scope is
optional once the reranker is on. Effort: S = under an hour, M = an evening, L = several evenings.

**A. Housekeeping (S)**
1. Sync the author's golden CSV (`wording_checked`, the four stray-script words) into `data/eval/`; decide on q116.
2. Use a new `--out` / `--misses` name per run (Run 5 overwrote Run 4's CSV).
3. Fix `data/raw/sources.csv` (Reassure 3.0 UIN `NBHHLIP27059V022627`, the CIS row UIN, three regulatory rows without
   URLs); commit code, tests, README and `.gitignore`.

**B. Know how much to trust the numbers, without new questions (S-M)**
4. Make the harness save one line per (row, question) instead of only misses, then compute **bootstrap confidence
   intervals** and **paired comparisons** between rows. With 78 questions a score of 0.92 is only known to about
   +/-0.06, but a paired test on the same questions is much tighter and answers "is rerank20 really better than
   hybrid?" properly. This replaces most of the need for more questions (see next section).
5. Sensitivity rows for RRF `k0` (10 / 60 / 100) and pool size (10 / 20 / 30), to show results do not hinge on defaults.

**C. Fix the failures we understand, with generic methods (M each)**
6. **Hinglish query normalisation**: have an LLM rewrite the question into plain English before retrieval (one fixed
   prompt, pinned model name). Not a hand-made word list built from the dev misses. One new row; judge it on the Hinglish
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

The golden set is 116 rows (106 with gold, split 78 dev / 28 test). Ways to get more out of it, from cheapest:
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