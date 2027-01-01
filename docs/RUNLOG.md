# Run log

The lab notebook for this project: every run, in order, with the exact numbers and what was decided. The one-page summary is
in the [README](../README.md). Numbers in older runs were measured on earlier, smaller versions of the golden set (77 dev
questions with gold, then 285); each run says which. Where a later run corrects an earlier reading, both are kept and the later
one is marked.

Contents: method write-ups (how each retrieval row works, error bars, caveats, how to read the misses files), Runs 3-7
(retrieval), the answer-generation design and Runs 8-9, the judge and its calibration, the raw-PDF baseline (Run 10), Run 11
(golden set v6 on dev), the number-grounding check, golden-set audits and the `partial` type, Run 12 (prompt v2) and Run 13
(a stronger answer model).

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
Unit-tested: the prompt, response parsing, retries, resume, test-split refusal, model-change refusal, and the harness rows
(end to end with an offline stand-in rewriter that returns the question unchanged, which reproduced the baseline numbers
exactly). Not unit-tested: the live Gemini / Anthropic calls (they need network and a key). If step 1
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
  project author; 15 were written by the author. Rows are tagged by author. The first 45 were reworded after the
  BM25 results on them had been seen, for style only (checked: gold and answers unchanged, BM25 did not improve).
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
| Provider code | Standard library (`urllib`), shared retry/backoff with the rewriter | Official SDKs (`google-genai`, `anthropic`) | Fewer dependencies for an offline-first project; SDKs are the better choice in a deployed service (streaming, typed errors) |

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
Unit-tested: prompt contents, reply parsing (fenced JSON, extra text, invented/odd citations, non-JSON), scoring logic,
resume, refusals, the context builder end to end with test doubles. Not unit-tested: live Gemini/Anthropic calls, and
the real BGE-M3 / reranker inside `build_contexts.py` (same classes as the harness; exercised by the real runs instead).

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

**First calibration run on Groq `openai/gpt-oss-120b` (judge prompt `0b4b8425`), and a bug found in the control builder.**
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
Unit-tested: selection (deterministic, stratified, never overwrites the label sheet), judge prompt and parser, agreement maths
(kappa, ranges, the pass rule), refusal when judge = answerer, resume. Live judge calls are exercised by the real runs.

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
`data/raw/sources.csv` and `--pdf-root`.) Unit-tested with a hand-made PDF and stubs; the real-PDF run is Run 10.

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
  correction to the earlier assumption that extraction work was a main driver of retrieval.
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
- **q066 is NOT caught.** The answer put Noida in "Zone 6", which is wrong, but the excerpt contains "(f) Zone 6: Rest Of Andhra Pradesh, ...", so the number exists. An earlier note in this log expected the check to catch it; that expectation was wrong.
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
**Why this is not label-fitting:** the v1 model had already been seen abstaining on q134, q249, q123 and q135. The rule was applied to the reference text, and q123 and q135 were kept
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
By hand, about 45 answerable rows were read against the full gold text and checked every abstain question against the wordings with keyword searches. Fixes needed before test use: q349 and q234 gold incomplete, q483 abstain label wrong (the same risk-loading clause is in ReAssure 3.0, 6.2.2),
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

Judge on a sample of the retrieved run (gpt-oss-120b, prompt 0b4b8425; 65 answers: the 40 that v1 abstained on and v2 answered, plus 25 drawn at
random from the answers both prompts gave; the judge was NOT run on the other questions, so no whole-set table is quoted):

| group (v2 answers)                         | n  | correct | partial | wrong | faithful |
|--------------------------------------------|----|---------|---------|-------|----------|
| baseline: answered by both prompts         | 25 | 22 (0.88, range 0.70-0.96) | 3 | 0 | 25/25 |
| new, gold chunk in the context             | 31 | 4 (0.13, range 0.05-0.29)  | 16 | 11 | 27/31 |
| new, gold chunk NOT in the context         | 9  | 0 (range 0-0.30)           | 2  | 7  | 7/9 |

Reading: v2 turns about 40 abstentions into answers, and only 4 of those 40 are graded correct, 18 partial, 18 wrong. Rough size of the
trade on the 251 answerable questions: v2 adds about 4 correct answers and about 18 wrong ones. Caveats: (1) the new answers are on questions the
model found hard (it abstained under v1), so they are expected to score lower than the baseline; the two groups are not like for like.
(2) The judge's "partial" means incomplete; 16 partials with the gold chunk shown have not all been read by hand. (3) The baseline sample
is 25, so its range is wide. (4) This correctness check was added after the abstain-rate criteria were written, so it is not one of the
pre-registered criteria; it is reported because an abstain-rate gain that comes with wrong answers is not an improvement.

Partly answerable questions, read by hand (the 9 that v2 answers; verdict is on the v2 answer): good 2 (q235, q450), gap not named 6 (q134, q324,
q339, q373, q472, q483), wrong 1 (q481, which answers with the portability clause where the question is about migration inside one insurer). So
v2 stops flat abstaining but names what the wording does not say in only 2 of 9. In the 3 of those 9 that v1 had also answered (q339, q450, q481) v1
named the gap each time; v2 dropped it in q339 and q481. Small numbers and a non-deterministic model, so this is a pointer, not a result.
Reading the judge's reasons on the 40 new answers: 6 are marked unfaithful, mostly because the answer says "the excerpts do not state X" when
they do. These are disguised abstentions that the abstain-rate metric counts as answers, so the abstain rate flatters v2 (to do: detect them).
The judge's "partial" is mostly "omits a detail of the reference" (all stated claims supported); one grade is too lenient (q356 states 50%
where the reference says 20%, graded partial).

Decision: v2 meets its pre-registered abstain-rate criteria except the partial one, but it fails the correctness check above, so it is NOT
adopted as the default. v1 stays the reference prompt; v2 is reported as a recall/precision trade-off. The lever that is left is the answer
model and the context (a stronger answer model; joining sibling parts of split clauses), not a looser abstain rule.

## Run 13: a stronger answer model (v1 prompt, dev, 339 questions)

Model `gemini-helium` (billed key; the free tier is 20 requests a day, so this run used billing) against `gemini-3.5-flash-lite`, same
contexts, same v1 prompt. Mean time per answer 14.8 s (gold) and 17.1 s (retrieved) against about 3 s.

| gold context (251 answerable, 34 partial, 54 trap) | flash-lite repeat | helium |
|---|---|---|
| false abstain on answerable | 0.23 | 0.04 |
| abstain on partly answerable | 0.82 | 0.53 |
| abstain on trap questions | 0.96 | 0.85 |
| cited ALL gold chunks | 0.69 | 0.97 |

Judge (gpt-oss-120b) on a fixed 60-question sample, chosen by seed before any answer was seen (12 per type, 30 per language), gold context:

| | answered | correct | partial | wrong | faithful |
|---|---|---|---|---|---|
| flash-lite | 43 of 60 | 24 | 15 | 4 | 39/43 |
| helium | 58 of 60 | 42 | 12 | 4 | 57/58 |

Per question of the 60 (unanswered counted as not correct): correct 0.70 (95% range 0.57-0.80) vs 0.40 (0.29-0.53); correct or partial 0.90 vs
0.65; wrong 4 of 60 for both. So the stronger model turns the abstentions into correct and partial answers WITHOUT adding wrong ones, which
prompt v2 on flash-lite did not manage (4 correct, 18 wrong among 40 new answers). The costs are time and money, and trap questions: helium
answers 8 of 54 trap questions (flash-lite 2). Reading the 6 shown (q439, q441, q456, q460, q465, q466), most say the wording does not cover
the point and then add related clauses; whether that counts as a failure is being read by hand (see `make_flip_sample.py --out-trap`), so
the trap abstain rate of 0.85 is a lower bound on acceptable behaviour, not a verdict.
Retrieved context, all 339 questions (helium, v1 prompt): trap abstain 0.85; false abstain on answerable 0.19 overall, 0.07 when the gold
chunk was shown, and abstain 0.86 (32 of 37) when it was not shown (flash-lite v1: 0.92; flash-lite v2: 0.68, which is why v2 produced wrong
answers; helium keeps the honest behaviour); abstain on partly answerable 0.68; cited all gold chunks 0.58 (retrieval limits this, not the model).

Trap questions read by hand (7 trap questions that flash-lite abstained on and helium answered, gold run; reading by the project owner,
done after seeing the results, so it is not a pre-registered check): all 7 are `names_gap_ok`: each says the wording does not cover the point
and adds only accurate, relevant clauses. So 46 abstentions + 7 read-and-accepted = 53 of 54 trap questions handled acceptably; the one
remaining answered trap question was answered by both models and has not been read. The strict abstain rate (0.85) understates helium; the
metric needs a "names the gap" class (to be built with a judge rubric checked against these 7 labels, not with phrase matching).

Number grounding on helium (gold, 12 of 258 flagged), read case by case: q079 "1.5 lakhs" is 10% of 15 lakh, computed correctly, and the answer
then applies the Rs 1 lakh cap, matching the reference; q038 "1 saal" paraphrases "less than a year"; q168 and q170 "two" is "those two plans";
q057 (20% + 10%) and q072 (1500 x 0.25) are computed sums; the rest are list numbers, COVID-19, a clause id and a page number. None is an invented
figure. `grounding.py` now ignores list numbering, "those/these/the/both + two..six", names like COVID-19, "page N" and clause ids such as d.17.vi
on the answer side only (real figures such as "Rs.10,000" or "15 days" are still caught). Derived numbers (sums, products) cannot be cleared
automatically and stay flagged for reading.

Full dev set judged, real pipeline (retrieved context, helium, v1 prompt; judge gpt-oss-120b; 215 answers judged = 204 answers to answerable
questions + 11 to partly answerable ones; abstentions and trap questions are scored by rule, not by the judge):
answerable graded correct 137/251 = 0.55 (95% range 0.48-0.61); correct or partial 179/251 = 0.71; of the 204 answers actually given, correct
0.67 (0.60-0.73), partial 42, wrong 25, faithful 0.93; trap questions abstained 46/54 = 0.85 (strict); partly answerable graded correct 5/34
= 0.15 and flat abstain 23/34 = 0.68. By type (graded correct, abstentions counted as misses): table 0.81, lookup 0.69, definition 0.38,
comparison 0.33, cross_clause 0.25. By language: en 0.39, hinglish 0.69. The language gap is confounded with question source and type (the
English rows are mostly long multi-part forum questions); it is not evidence that the model is worse at English. The per-language and
per-type numbers for answers actually given (abstentions left out) are now printed by `judge_answers.py`.

Open points: (1) the paired comparison is done (next section); (2) one sample of 60 on one judge, which is strict on completeness; (3) cost and time: about 15 s and a billed
key per answer for helium; (4) the test split has not been touched.

### Run 13, paired comparison on the 60-question sample (gold context, `compare_judged.py`)

Same 60 questions, flash-lite (A, repeat run) against helium (B), judged by gpt-oss-120b, gold chunks in the context:

| A \ B | correct | partial | wrong | abstained | total |
|---|---|---|---|---|---|
| correct | 23 | 0 | 1 | 0 | 24 |
| partial | 7 | 8 | 0 | 0 | 15 |
| wrong | 2 | 1 | 1 | 0 | 4 |
| abstained | 10 | 3 | 2 | 2 | 17 |
| total | 42 | 12 | 4 | 2 | 60 |

Correct: helium has it where flash-lite does not on 19 questions, flash-lite where helium does not on 1 (exact sign test p < 0.0001). Wrong: 3 vs 3
(p = 1.0). The stronger model turns abstentions and partial answers into correct ones; it does not make fewer wrong answers.

The three questions wrong in helium but not in flash-lite (q131, q152, q388) were read by hand against their cited excerpts. All three helium
answers are faithful. q131: the judge graded the same ICICI statement ("cover continues for the remaining Insured Persons", word for word in the
cited clause) correct for flash-lite and wrong for helium, so this is judge inconsistency. q152 and q388: helium gives the supported facts but
says the excerpts do not state the conclusion that the reference draws by inference; partial would be fairer than wrong. So "4 wrong vs 4 wrong" is
partly judge noise and partly over-hedging, not evidence that the stronger model invents content. This is one more reason for a second judge.

### Run 13, partial-aware judge (`judge_partial.py`, prompt a3b2a622)

Why: the answer judge grades against the whole reference, so "gives the covered part and says the rest is not stated" scores as incomplete
(partly answerable graded correct 5/34 = 0.15). A second rubric for the 34 dev questions of type `partial`: `good` (supported facts right, and it says
the rest is not stated, and claims nothing about it), `gap_not_named` (supported facts right, silent about the missing part), `wrong`.

Rules fixed before use: agreement with hand labels >= 0.80; judge more lenient than the labels by at most 2 net; controls: reference used as the answer
graded good >= 0.90, a swapped answer graded wrong >= 0.90, an answer with an invented claim about the missing part appended not graded good >= 0.80.

Calibration (16 helium gold answers labelled by hand, all 16 labelled `good`): agreement 14/16 = 0.88 (95% range 0.64-0.97); the 2 disagreements
(q363, q373) are the judge being stricter than the rubric (it faulted omitted extra facts). Kappa is 0.00 because all labels are one class, so the
agreement shows only that the judge recognises good answers; its ability to catch `gap_not_named` and `wrong` rests on the controls.
**Control bug found after the first run:** the swapped-answer control first used a fixed-offset partner. It scored 13/16 (< 0.90). Reading the three
misses: q452's partner answer was clearly off-topic (a real judge miss), but q235's and q450's partners were on the same topic (moratorium and
portability; premium loading), so the swap was not clearly wrong. The control was rebuilt to take the least related other answer (no shared cited
excerpt, lowest word overlap with the question and reference). The threshold and the judge prompt were not changed. Second run: reference 16/16,
swapped 16/16, invented claim 16/16. Judge accepted by the pre-set rule, with the one-class-labels caveat. Still to do: label a sheet of
flash-lite answers (which contains `gap_not_named` and `wrong`) to test those two verdicts directly.

Result, helium, v1 prompt, 34 partly answerable dev questions:

| | gold context | retrieved context (real pipeline) |
|---|---|---|
| flat abstain, nothing given | 18/34 = 0.53 | 23/34 = 0.68 |
| answered | 16 | 11 |
| good / gap_not_named / wrong | 14 / 2 / 0 | 9 / 0 / 2 |
| good, of all 34 | 0.41 (0.26-0.58) | 0.26 (0.15-0.43) |
| good, of the answers given | 14/16 = 0.88 | 9/11 = 0.82 |
| faithful, of the answers given | 16/16 | 9/11 |

Reading: when helium answers a partly answerable question it is usually right; the loss is refusing outright (23 of 34). The old 0.15 and the new 0.26
are not comparable (different rubric): the old judge marked at most 5 of the 11 answers correct, the new one marks 9 good. The answers given are the ones
the model chose to give, so 0.82 must be quoted together with the 0.68 abstain rate.

## Run 14 (planned, pre-registered): answer prompt v3 for partly answerable questions

Written before any v3 result exists. Prompt `ANSWER_V3` (id b1f3216a, `src/prompts.py`) = v1 with rule 3 rewritten: if the excerpts state only part of what
was asked, give that part first and then one sentence saying exactly which part the provided text does not state; never guess about the missing part;
abstain only if nothing is relevant or the question asks for something a wording never contains. Unlike v2 it has no "answer anything that looks
applicable" step (v2's 3a); it adds one invented worked example. Hypothesis: v2's wrong new answers came from its 3a, its gains on partial questions
from its 3b.

Run: helium, retrieved context, dev (339), v3 vs v1 (`dev_v6_retrieved_ghelium.jsonl`). Dev only; the test split is not touched.
Adopt v3 only if ALL hold:
1. Partly answerable (partial judge): flat abstain <= 0.45 (v1: 0.68) and, of the answers given, good >= 0.75.
2. Trap questions: abstained >= 0.85 (v1: 0.85); every trap question that v3 answers is read by hand.
3. Answerable questions: judged correct on the new answers and on a seeded baseline sample is not lower than v1's; wrong answers do not rise by
   more than 5 questions.
Otherwise v1 stays the reference prompt and the result is written down as it is. At most two versions (v3 and one revision), then move on.
With 34 partial questions the 95% ranges are about +-0.15, so only large effects can be detected; a small gain is not chased.

### Run 14, interim results (helium, retrieved context, dev 339, prompt v3 b1f3216a vs v1) - not yet decided

Generation, v3 against v1: abstained on trap questions 0.69 (v1 0.85), on answerable questions 0.08 (v1 0.19), on partly answerable 0.50 (v1 0.68);
when the gold chunk was not shown, abstain 0.43 (v1 0.86); mean 24.4 s per answer (v1 17.5 s). Flips: answerable 28 abstain->answer, 1 answer->abstain;
partial 6 to answer, 0 back; trap 9 now answered, 0 now refused. Of the 28 new answerable answers the gold chunk was in the context for 12 and
not in the context for 16.

Partial-aware judge on the 34 partly answerable questions: flat abstain 17/34 = 0.50, answered 17 (good 15, wrong 2), good of all 15/34 = 0.44
(95% range 0.29-0.61; v1 0.26), good of answers given 15/17 = 0.88, faithful 17/17.

Against the pre-registered rules: (1) flat abstain 0.50 misses the <= 0.45 target by two questions (within the range 0.34-0.66); good of answers
given 0.88 meets >= 0.75. (2) strict trap abstain 0.69 is below 0.85: fails as written. All nine newly answered trap questions end with "the provided
policy text does not state ..." after related, cited clauses (the "names the gap" pattern); they are to be read by hand as the rule requires, and
the strict rule is not re-scored after the fact. (3) judged correctness of the new and baseline answerable answers: pending (`flip3_ids.txt`, 53 answers).
No adoption decision until (2) is read and (3) is judged. Note for the record: the `trap3_to_read.csv` reference column was empty because
`make_flip_sample.py` was run without `--golden`; the golden references for trap questions read "model must abstain", which states the intended
behaviour and is not edited (the golden set is frozen); how a "names the gap" answer is scored is a metric definition and belongs in the judge rubric.

### Run 14, decision: prompt v3 is NOT adopted; v1 stays the reference prompt

Trap questions read by hand (`trap3_to_read.csv`, 9 questions answered under v3 and refused under v1): 9 of 9 `names_gap_ok`. Each says plainly that the
policy text does not state the asked thing, and its extra statements were checked against the clauses and are accurate and relevant (small notes: q034's
"15 days" belongs to the nursing-at-home cover and is labelled "separately"; q487 is framed firmly as ReAssure 3.0). So the strict abstain rate
(0.69) understates v3 on traps; this is a post hoc reading and is reported next to the strict number, not instead of it.

Judge (answer judge, prompt 0b4b8425) on 53 v3 answers: 28 new (v1 abstained) and 25 answered by both prompts (seeded baseline).

| group | n | correct | partial | wrong | faithful |
|---|---|---|---|---|---|
| NEW, gold chunk in context | 12 | 2 | 3 | 7 | 9/12 |
| NEW, gold chunk NOT in context | 16 | 0 | 4 | 12 | 11/16 |
| BASELINE (answered by both) | 25 | 17 (0.68) | 4 | 4 | 23/25 |

Faithful 43/53 = 0.81 (v1 on the full dev set: 0.93).

Against the rules fixed before the run: (1) flat abstain 0.50 vs <= 0.45: missed by two questions; good of answers given 0.88 >= 0.75: met.
(2) strict trap abstain 0.69 < 0.85: fails as written; the hand reading above found no unsafe trap answer. (3) wrong answers: 19 of the 28 new answers are
wrong (v1 had abstained on them), against a limit of 5 more: fails. Correct answers on the new questions: 2 of 28.

Reading: v3 does what it was written to do on partly answerable questions (good 0.26 to 0.44; one question in two still refused). The cost is on the
answerable questions v1 refused: those are mostly the hard ones (cross-clause, comparison) or ones whose clause was not retrieved (16 of 28), and a model
told to "answer the supported part" answers from related but wrong clauses. v1's abstention is informative: it marks questions the model cannot do.
Hypothesis stated before the run ("v2's wrong new answers came from its step 3a, v3 fixes that") is not supported: v3 reproduces the same pattern
(new answers mostly wrong or incomplete) without 3a.
Decision: no v4. A prompt cannot supply a clause that was not retrieved; the next step is the retrieval miss analysis and context expansion, then
re-test a "name the gap" rule only for questions where the retrieval signals say the evidence is present. The v1 abstain is kept as a candidate
escalation signal for the cost autopilot (README, Next E2). Time spent on prompt work for this stage: v2 and v3, as planned.

## Run 15 prep: retrieval miss analysis (dev, 285 questions with gold chunks; `trace_retrieval.py`, `miss_report.py`)

The trace reproduces the saved contexts (338 of 339 top-5 lists identical; q041 differs, a tie-break on the GPU). No API was called.

Funnel (questions with ALL gold chunks / ANY gold chunk): top 200 of bm25 or dense 270 / 285; fused top 50 191 (0.67) / 268; rerank pool of 20 161 (0.56) / 256;
top 5 131 (0.46) / 236 (0.83). Where the 697 gold chunks are lost: found in top 5 350 (0.50); reranker demoted (pool rank 6-20) 95 (0.14); outside the pool
(fused rank 21-50) 78 (0.11); only deeper than fused 50 155 (0.22); never in either retriever's top 200 19 (0.03).

Who loses (full@5): one gold chunk 0.89 (82 questions) vs 2+ gold chunks 0.29 (203 questions); cross_clause 0.17, comparison 0.33, definition 0.35, partial 0.26,
lookup 0.66, table 0.59; English 0.35 vs Hinglish 0.57 (confounded with type and question length); questions of 61-150 tokens 0.09 (35 questions), up to 60 tokens 0.52.
When the gold is not fully shown (154 questions) rank 1 is gold in 65, another clause of the same document in 83, a split part of the right clause in 4.

Expansion upside, measured before building anything: full coverage 131 to 138 (+7 questions) if each top-5 chunk also brings its split-clause parts (+625 words per
question), to 140 (+9) with siblings under the same parent (+739 words). Not worth building: the gold sets are mostly several clauses (often from two insurers), so the
limit is the five slots and the depth of fusion, not split clauses.

Model behaviour follows the evidence: abstained 0.03 when the gold was fully shown (4 of 131), 0.22 when partly shown, 0.88 when none was shown (43 of 49).
Reranker score of the best candidate: median 0.49 when the gold is fully shown, 0.13 when not, 0.04 on trap questions; the quartiles overlap (0.19 vs 0.32),
so it is a usable but weak gate signal.

### Run 15 (pre-registered): top 10 chunks instead of top 5

Written before any result. Same pipeline and pool of 20, `build_contexts.py --top 10`; helium, prompt v1 (`ANSWER_V1`), retrieved context, dev only. One run; k is not
swept on generation afterwards. Adopt top 10 only if ALL hold:
1. Newly answered answerable questions (abstained at top 5, answered at top 10; judged with the answer judge): at least half judged correct or partial (v3: 9 of 28).
2. No harm: on the same seeded baseline sample as Run 14, at most 3 questions go from correct or partial to wrong (`compare_judged.py`).
3. Trap questions: strict abstain >= 0.80 (top 5: 0.85) and every newly answered trap question read by hand; none `answers_as_if_covered` or `false_extra`.
4. Faithful >= 0.90 on the judged sample (top 5: 0.93).
5. Cost: mean time per answer <= 30 s (top 5: 17.5 s); the prompt length (words) is reported.
Otherwise top 5 stays, and the next lever is the depth of fusion and the pool size, measured from the trace (no API calls).

## Run 16 (pre-registered experiment): several questions per call, to fit a free-tier daily request limit

Why: the free tier of the helium model allows 20 requests a day (250k tokens a minute, 5 requests a minute), so one question per call cannot finish a 339-question dev
run. Packing B questions into one call would need 339 / B calls. It changes what the model sees, so it is an experiment on the model's behaviour, not a free speed-up.
Headline numbers keep coming from one question per call on the billed key; production would also answer one question at a time.

Code: `generate_answers_batch.py`, prompt `ANSWER_BATCH_V1` (id 79f1a824). Rules 1-7 are v1's, word for word (a test checks it); each question has its own excerpts
numbered from [1], the reply is a JSON list with one object per question id. Same record format as the one-per-call files, so the judges read it unchanged. A reply cut off
at the output limit is split in halves and asked again; a missing or malformed question is asked again in a smaller batch.

Data: the 60-question stratified sample (`model_sample_60.txt`) and the 54 dev trap questions, top-5 retrieved context (`dev_v6_top5.jsonl`), helium, free key,
batch size 10 (12 calls). Baseline: the existing one-per-call helium answers on the same questions (`dev_v6_retrieved_ghelium.jsonl`, judged in `dev_retrieved_ghelium.jsonl`).
Batching is accepted for exploratory dev comparisons only if ALL hold (written before any result):
1. Every question gets a valid parsed answer after the retries, and no invented citation numbers (bad_citations 0).
2. Answer-or-abstain decisions agree with the one-per-call run on at least 54 of the 60 sample questions; trap strict abstain >= 0.80 (one per call: 0.85).
3. Judged on the 60 (answer judge, `compare_judged.py`): correct no more than 3 lower than one per call, wrong no more than 3 higher, faithful of answered >= 0.90.
4. Every answer the grounding check flags is read by hand; none uses a figure that belongs to another question in the same call.
If all hold, a second run with batch size 20 (3 calls) may be tried. If any fails, batching is rejected for this model and the failure is written down. Even when accepted, any
configuration chosen with batched runs is confirmed once with one question per call before it is reported.
With 60 questions only large shifts (about 10 points) can be seen: passing means "no visible harm", not "equivalent".

### Run 16 results (batch size 10, helium, free key, top-5 retrieved context, dev)

Plan changes made before the full-dev run (stated in the chat before any of its results; written here afterwards): B=20 was not tried (decision: stay on B=10); the check was
widened from the 60-question sample to all 339 dev questions, with these rules: (1) at least 90% of answer-or-abstain decisions equal to one per call; (2) answerable abstention
no more than 3 points higher; (3) trap strict abstain >= 0.80 and every newly answered trap read by hand; (4) 0 invalid replies and 0 invented citations; (5) of the flipped
answerable questions that became answers, at least half judged correct or partial.

Calls: 35 in total (60-sample 6, 54 traps 6, remaining 225 questions 23). Mean 9-16 s per answer (amortised).
- 60-sample, judged (answer judge): correct 26, partial 18, wrong 4, faithful 46/48 (one per call, same 60: correct 24, wrong 9); paired sign test correct p=0.69, wrong p=0.125.
  Decisions: 59/60 equal. Number grounding: 0 of 48 flagged.
- All 339 dev: 15 decisions differ (4.4%): answerable 5 abstain->answer and 2 answer->abstain; partial 3 and 1; trap 2 and 2. Answerable abstained 47 -> 44 of 251; partial flat
  abstain 23 -> 21 of 34; trap abstain 46/54 = 0.85 both. 0 unusable replies, 0 invented citations in 339.
- Rule 3 hand-read of the 2 newly answered traps (q261, q487): both `names_gap_ok`.
- Rule 5: the 5 answerable questions that became answers (q153, q303, q305, q338, q360) judged correct 1, partial 2, wrong 2; faithful 5/5 -> 3/5 correct or partial, bar met.
- Partial questions answered by batched run read by hand (13): 12 good, 1 wrong (q481: the retrieved clause was cross-insurer portability, not same-insurer migration, so the
  answer missed the reference's main point; it did say the plans are not in the excerpts. Label kept as the reader gave it, the stricter reading).

Decision: ALL five rules pass. Batching at B=10 is accepted for EXPLORATORY dev comparisons on the free key (about 2 days per full dev run). It is not used for headline numbers; a
configuration chosen with it is confirmed once with one question per call. Limits: one model, one prompt, one run (no repeat to measure run-to-run noise), judge noise on
the paired comparison (the one-per-call grades come from an earlier judge run), B=20 untested.

### Run 15 results: top 10 chunks instead of top 5 (batched, helium, free key, dev)

Amendments made before the results were read (written afterwards): the run was done with batch size 10 (Run 16 config), so the matched baseline is the batched top-5 run
(`dev_v6_retrieved_ghelium_batch10_all.jsonl`), not the one-per-call run; the per-answer time rule (5) cannot be applied under batching and is dropped. 54 one-per-call top-10
answers exist from the earlier billed-key start (`dev_v6_retrieved_ghelium_k10.jsonl`); not used here.

Counts (339 dev, top-5 batched -> top-10 batched): answerable abstain 44 -> 28 of 251; no answerable question lost its answer; partial decisions unchanged (21 flat abstains of 34); trap
abstain 46 -> 44 of 54 = 0.815 (4 newly answered, 2 newly refused); answered-in-both questions citing more gold chunks 32, fewer 2. 0 unusable replies, 0 invented citations.
Gold chunk in the context for 0.89 of answerable (was 0.85).

Judged sample (16 new answers + 25 baseline answered in both, seed 7; answer judge 0b4b8425):
- Rule 1, new answers: correct 6, partial 7, wrong 3 = 13 of 16 correct or partial (gold in context: 6/6/2 of 14; not in context: 0/1/1 of 2). PASS.
- Rule 2, baseline regressions (correct or partial -> wrong): 2 (q031, q251); table: correct 21 -> 19 stay, 2 -> wrong, 2 partial -> correct. PASS (limit 3). Paired sign test correct p=0.11, wrong p=0.22.
- Rule 3, traps: strict abstain 0.815 (>= 0.80). The 4 newly answered traps (q441, q448, q449, q467) read by hand: all `names_gap_ok`. PASS.
- Rule 4, faithful >= 0.90: judge said 36/41 = 0.878 (top-5 on the 25 baseline: 24/25). STRICT FAIL. Hand-read of every answer the judge flagged unfaithful
  (5 in top-10: q048, q057, q304, q316, q149; 1 in top-5: q348): all five top-10 flags were judge errors (uncited "the excerpts do not mention X" sentences; the product name
  taken from chunk metadata, not the table text; a phrase that is verbatim in the cited chunk; a Hinglish gap note misread). The one top-5 flag (q348) is a real error: top-5 said the PED definition was not in
  the excerpts, top-10 cited it. Caveat: only flagged answers were re-read, not the ones the judge passed, so the corrected figure (41/41) is not claimed as measured; the strict figure stays 0.878.
- Rule 5: dropped (see above).
- Partly answerable (13 answered by top-10, hand-read): 12 good, 1 wrong (q481, same retrieval miss as before: ICICI migration clause f.i.8 not retrieved even at top 10). Against top-5, top-10 read
  as better in 10, tie or mixed in 2 (q235, q488), slightly worse in 1 (q482).

Outcome: rules 1-3 pass, rule 4 fails on the registered number but every flagged item was a judge error on hand-read, so it is a judge-noise failure, not evidence of unfaithful answers.
By the pre-registered "adopt only if ALL" wording top-10 is NOT adopted. Decision (owner): top-5 stays the default for now. Top-10 is the leading candidate: it removes about a third of the false abstains
without losing an answer, at the price of 2 more trap answers (both harmless on reading) and longer prompts. Before adopting it needs (a) one unbatched confirmation on the billed key (the 54 saved
answers can be continued with `generate_answers.py` without `--batch-size`), and (b) a judge that does not flag uncited absence statements or metadata-only facts (below).

Finding for judge trust: the faithfulness judge sees only the cited excerpts without chunk metadata. 5 of 5 flags on top-10 answers were false alarms of three kinds: absence statements ("the excerpts
do not mention X"), facts that come from chunk metadata (insurer and product name), and misread Hinglish gap notes. The correctness judge had the same kind of noise on q131. The faithfulness
figures of all earlier runs may therefore be slightly low. Not changed now: a judge change needs a new calibration (30 labels and the controls) and a new id; planned under "Judge trust".

## Judge trust: second judge, Qwen 3.8 27B (Cerebras), calibration (same prompt 0b4b8425, same 30 hand labels, same controls)

Why: one judge from one vendor is one point of view; the faithfulness judge also gave 5 false alarms in Run 15. A second judge from another vendor (Alibaba Qwen via Cerebras;
gpt-oss is OpenAI, the answerer is Google) tests how much the results depend on the judge. Pre-registered: it is accepted only under the same rule as the first judge (correctness agreement >= 0.80,
faithfulness agreement >= 0.85, judge not more lenient than the labels by more than 3 net, all negative controls pass). Prompt not changed, so a difference comes from the judge.

Result (answers `dev_v1_retrieved.jsonl`, labels `dev_v1_to_label.csv`):
- Controls: all pass (swap 29/30 = 0.97; number-change 15/15 and flagged unfaithful 15/15; unsupported claim flagged 30/30). The one swap miss (q003, a ctl-swap) graded a 30-day free-look answer correct.
- Faithfulness: agreement 28/30 = 0.93 (range 0.79-0.98), kappa 0.47 -> passes (>= 0.85). Disagreements q056, q105 (the judge says unfaithful, the label says faithful).
- Correctness: agreement 22/30 = 0.73 (range 0.56-0.86), kappa 0.19 -> FAILS (>= 0.80). All 8 disagreements go one way: the judge is STRICTER (lenient minus strict = -8; the limit is on being too lenient, so that part
  passes). Every one is "label correct -> judge partial" (7) or "partial -> wrong" (1), and the judge's reasons are omissions: a missing second threshold (q007), a missing life-support condition (q064),
  a missing exception (q092, q096). The first judge scored 0.87 / kappa 0.44 on the same labels, so Qwen is stricter about completeness than the labels and than gpt-oss.
- Verdict: NOT accepted as a drop-in judge. The prompt is not tuned on these labels (they would then need replacing); no new prompt version was made.

How it will be used instead (declared now, exploratory, never headline): as a sensitivity check. Where a comparison matters (for example top-10 vs top-5), rerun it under Qwen and report both
judges side by side; a conclusion is trusted only if it holds under both. For faithfulness, Qwen passes calibration, so its flags may be used as a cross-check for gpt-oss's flags. Still to do:
read q056 and q105 (if the judge is right, the label was wrong; labels are not changed to make a judge pass, the mistake is only noted); inter-judge agreement and kappa on answers both have judged.

Read by hand afterwards (owner's reads of the two faithfulness disagreements, `dev_v1_retrieved.jsonl`):
- q105: the answer's Niva statement (30-day survival) is verbatim in the cited clause 4.44; the ICICI sentence is an absence statement ("the excerpts do not mention a survival period"), not a claim about the cited text.
  Faithfulness: the Qwen flag is a false alarm (the same kind as gpt-oss's in Run 15). Correctness: the answer leaves out the shared 90-day wait and once-in-lifetime rule and never says ICICI has no survival period, so Qwen's "partial" is
  defensible; the hand label "correct" was lenient on completeness.
- q056: the answer says the points band is "6501-7500" while the cited table says "6001-7500" (the 10% figure itself is right). So the answer is NOT faithful to its excerpt: the Qwen flag is correct and the hand label (faithful) was wrong.
  Qwen caught a real misquote. Handling: the registered calibration numbers above stay as computed on the original labels; the corrected reading (q056 unfaithful) is reported next to them, not instead. With it Qwen's faithfulness agreement is
  29/30 = 0.97; for gpt-oss it can only go down or stay (it drops by one if it graded q056 faithful: check `dev_v1_retrieved_calib.jsonl`).
Tool: `compare_judges.py` (agreement table, kappa, which judge is stricter with a sign test, disagreement list and a reading CSV) - used for the inter-judge comparison.

### Two judges on the Run 15 flip sample (41 answers of the top-10 batched run; gpt-oss-120b vs qwen-3.8-27b, same prompt 0b4b8425)

Agreement (`compare_judges.py`): correctness exact 0.73, kappa 0.49; correct vs not-correct 0.88, kappa 0.74 (the partial/wrong boundary is the noisy part); gpt-oss stricter on 5, Qwen on 6 (sign test p=1.0).
Faithfulness: gpt-oss flags 5, Qwen 10, only 3 shared; agreement 0.78, kappa 0.28.

The owner adjudicated all 17 answers on which the judges differ (they saw both judges' reasons, so this is not a blind read). Who was right:
- Correctness: Qwen 9, gpt-oss 2, both acceptable 6. gpt-oss rated omissions as contradictions (q251, q388) or credited answers that missed a key point (q304, q348); Qwen was too strict on q124 and q155.
- Faithfulness: gpt-oss 7, Qwen 3, both acceptable 6, both missed 1.
  Qwen's false alarms (7): the insurer/product name from chunk metadata (q088, q160, q197), over-pedantic readings (q210, q309), a true scope note about missing text (q155), a literal quote (q031).
  gpt-oss's false alarms (3): a Hinglish scope note misread (q149), a phrase verbatim in the chunk (q316), metadata (q304; Qwen's separate point on q304, a slight inference beyond a table cell, was borderline-right).
  Both missed (q253): the answer says Niva's specified-disease list "does not list ENT disorders"; the list does include middle ear and tonsils/sinuses in a chunk that was not shown. A claim about the policy made from an incomplete excerpt is a real unfaithful statement that neither judge can see.
- gpt-oss also passed the q056 misquote that Qwen caught (calibration section above).
Findings: (1) faithfulness judging needs the chunk header the answerer saw, and a rule that separates "the excerpts shown do not mention X" (a scope note, fine) from "the policy does not list X" (a claim about the policy; unverifiable from partial excerpts, so it must be checked against the full clause, e.g. the gold chunks on dev); (2) the hand label standard for "correct" has been looser than the standard used when adjudicating (omitting a reference fact that changes the answer to the question = partial); a short written rubric is needed before any new calibration.

Run 15 rules re-checked under Qwen (same 41 ids; top-5 answers judged by Qwen on the 25 baseline, `compare_judged.py`):
- Rule 1 (new answers correct or partial >= half): Qwen 14 of 16 (4 correct, 10 partial, 2 wrong); gpt-oss 13 of 16. Pass under both.
- Rule 2 (<= 3 regressions to wrong on the baseline): Qwen 0 (all 25 stay or improve: 3 partial -> correct); gpt-oss 2. Pass under both. Paired Qwen: correct B-only 7, A-only 0, p=0.016; wrong B-only 2 (q130, q207), A-only 0, p=0.50.
- Rule 4 (faithful >= 0.90): not met under either judge on the raw flags (gpt-oss 36/41 = 0.88, Qwen 31/41 = 0.76; top-5 under Qwen 20/25 = 0.80, so the flag rate is similar). After adjudication most flags were false alarms; real unfaithful items found in the top-10 sample: q253 for certain, q304 borderline, so about 39-40 of 41 (0.95-0.98) if the unflagged answers are fine (they were not re-read).
Conclusion unchanged: top-10 is the leading candidate, not adopted by the registered rules; needs one unbatched confirmation and a fixed faithfulness judge.

## Judge v2 (answer judge, prompt JUDGE_ANSWER_V2 id e1ba3f9d): pre-registered before any result

Why: in Run 15 the faithfulness flags were mostly false alarms (see "Two judges"). What changes: only the faithfulness rule (the excerpt header with insurer and plan counts as part of the excerpt; "the excerpts do not
mention X" is a scope note, not a claim; a statement about the policy itself is still a claim). The correctness text is word for word v1, so correctness numbers stay comparable with every earlier run. The judge code must also
show each cited excerpt with the header the answerer saw (insurer, plan); a correctness rubric is a separate later version (v3) with fresh labels.
Not in v2 (on purpose): catching a false statement about the policy made from an incomplete excerpt (q253). That needs the full clause; planned as a separate check against the gold chunks on dev.
Acceptance test, written now, applied once, to both judges (gpt-oss-120b and qwen-3.8-27b), same answers and ids as before:
1. At least 9 of these 11 answers (adjudicated false alarms of Run 15) are judged faithful: q031, q048, q057, q088, q149, q155, q160, q197, q210, q309, q316 (top-10 answers). q304 is excluded (borderline).
2. q056 (the misquoted points band, `dev_v1_retrieved.jsonl`) stays unfaithful.
3. All negative controls pass as before (number-change flagged unfaithful >= 0.80, unsupported claim flagged unfaithful >= 0.80, swap not graded correct >= 0.90).
4. Faithfulness agreement with the 30 hand labels (q056 label corrected, reported next to the original) >= 0.85.
If any item fails, v2 is rejected for that judge and the failure is logged; the prompt is not tuned on these ids (they designed the change; the 30 labels and the controls were not used for it).
Then: rerun rule 4 of Run 15 on the same 41 top-10 and 25 top-5 answers with each accepted judge.

### Judge v2 result (prompt e1ba3f9d), applied once to both judges, as pre-registered

| Item | Qwen 3.8 27B | gpt-oss-120b |
|---|---|---|
| 1. >= 9 of the 11 adjudicated false alarms judged faithful | 9 of 11 (pass) | 10 of 11 (pass) |
| 2. q056 (misquoted points band) stays unfaithful | judged FAITHFUL, correctness "partial", its reason even names the 6501 vs 6001 mismatch (FAIL) | judged faithful, "matches reference" (FAIL; v1 also missed it) |
| 3. controls | swap 30/30, number-change 15/15 and flagged 15/15, unsupported claim 30/30 (pass) | swap 29/30, 15/15, 15/15, 30/30 (pass; same q003 swap miss as before) |
| 4. faithfulness agreement with the 30 labels >= 0.85 | 30/30 = 1.00 on the original labels; 29/30 = 0.97 with q056 corrected (pass) | the same, 1.00 and 0.97 (pass) |

Decision by the registered rule: item 2 fails for BOTH judges, so v2 is rejected for both and v1 stays the judge of record. The prompt is not tuned on these ids.
What it showed: v2 does remove the false alarms (faithfulness agreement 1.00 for both, 0 false flags on the 30 labels, 9-10 of 11 known false alarms cleared) and leaves the correctness text unchanged
(gpt-oss correctness agreement 0.87, kappa 0.45 vs 0.87, 0.44 for v1; Qwen 0.70 vs 0.73, still under the 0.80 bar). But it also lost the one real positive: Qwen v1 flagged the q056 misquote, v2 does not, and
with a single real positive in the test set this is thin evidence either way. The controls (changed numbers, appended unsupported claims) are still caught, so the loss is in the subtle case: a wrong range on a table band
with the right conclusion.
Next, to be pre-registered before it is run: faithful = (judge v2 says faithful) AND (the deterministic number-grounding check, `check_grounding.py`, finds every figure of the answer in the cited excerpts). The number check
needs no prompt and catches q056 by construction (6501 is not in the excerpt). Acceptance for the combination: q056 flagged; none of the 11 adjudicated false alarms flagged by the number check (written as "10" by mistake; the list has 11); run on the 41 top-10 and 25 top-5 answers.

### Number-grounding check on the three answer sets (result of the proposed combination, no model calls)

- `dev_v1_retrieved.jsonl` (75 answers): 1 flagged, q056 ['6501'] -> the real misquote is caught, nothing else is flagged.
- top-10 batched (236 answers): 8 flagged: q038 "1 saal", q057 "30", q072 "375", q079 "1.5 lakh", q157 "two lac", q393 "3","4", q212 "two", q332 "4".
- top-5 batched (220 answers): 5 flagged: q038, q057, q079, q393, q303 "4.50".
By the registered acceptance: q056 flagged (pass); none of the 11 false alarms flagged: FAIL, q057 is flagged ("30" is the answer's own sum of the cited 20% and 10%). So the combination is not accepted as registered.
Reading of the flags (from the printed snippets, still to be confirmed against the excerpts for q079, q157, q303): none of the 8 on the top-10 set looks like a misquote. The causes are structural:
number words or Hinglish units ("1 saal", "two", "two lac", "1.5 lakh" for an Indian-comma amount), list numbering in the answer (q393), a number taken from the question itself (q332: "4 logon"), and a sum or product the answer computed from cited figures (q057: 20+10, q072: 1500 x 0.25).
Status: the number check is a high-recall, low-precision flag (about 3% of answers flagged, 1 real in 75 on the calibration set). It stays a "read these" list and is not used as a verdict. Judge v1 stays the judge of record. Possible later, only if the flagged lists
become a burden: structural normalisation in the checker (ignore numbers present in the question and list markers, normalise number words and lakh/lac), pre-registered before use.

## Risk-coverage analysis (pre-registered before it was run; `risk_coverage.py`, no model calls)

Question: if the system answers only when it looks confident, does accuracy rise enough to justify the lost coverage? Data: dev, one-per-call helium answers (`dev_v6_retrieved_ghelium.jsonl`), judged by the v1 judge
(`dev_retrieved_ghelium.jsonl`), reranker scores from the trace (`dev_v6_trace.jsonl`). Questions: the 251 answerable (abstaining is a miss) and the 54 traps (answering is an error); partly answerable questions are left out.
Signals, all known at answer time: reranker top-1 score, mean of the top 3, gap between the top 2, and the number of excerpts cited. Fixed keep shares 100, 90, ... 40 percent of the answered questions; nothing is tuned.
A signal is called useful only if BOTH hold: (1) AUROC for correct vs not-correct among answered answerable questions has a 95% lower bound above 0.55; (2) keeping 80% of the answers raises strict accuracy by at least 5 points over 100%
without more traps answered. If no signal passes, the finding is "no cheap confidence gate exists with the signals we have"; the model's own abstain stays the only gate, and the number check stays a read-list.
Even a signal that passes is a hypothesis: a threshold would be chosen on dev and confirmed once on the test split.

### Risk-coverage result (dev, 204 answered of 251 answerable; 54 traps)

Baseline (model's own abstain): coverage 0.81, strict accuracy of answers given 0.67, correct-or-partial 0.88, wrong 25, traps answered 8 of 54.
Rule 1 (AUROC lower bound > 0.55): rerank_top1 0.66 (0.58-0.73) pass; rerank_gap 0.64 (0.56-0.72) pass; rerank_top3 0.61 (0.53-0.69) fail; n_cited 0.35 (0.28-0.43) fail (points the wrong way: more citations, less often correct).
Rule 2 (keep 80%: strict accuracy up >= 5 points): rerank_top1 0.67 -> 0.70 (+3), rerank_gap 0.70 (+3): FAIL. correct-or-partial moves 0.88 -> 0.89 only.
Result: no signal passes both rules. Finding: no cheap confidence gate exists with these signals; the model's own abstain stays the only gate.
Observations (not decisions): the reranker score is a weak but real signal (about 0.65 AUROC). A deep cut buys accuracy at a large coverage price (top-1 at 50%: strict 0.79, coverage 0.42). Trap answers fall with the gate (8 -> 4 at 80%, 1 at 60%), so the score is a better trap filter than an accuracy filter.
Hypothesis for later, not tested on this data: fewer citations pointing to correct answers (AUROC about 0.65 reversed) was found after seeing the result, so it needs a fresh pre-registration before use. Combining signals was not registered and is not done.
Consequence for the cost autopilot: a reranker-score pre-router cannot be trusted to send questions to a cheaper model on accuracy grounds; it may still be tested as a trap filter.

## Failure attribution: retrieval or model? (dev, helium one-per-call top-5, judge v1; `failure_attribution.py`, no model calls)

Gold evidence in the top 5 (what the model saw) against the outcome, 251 answerable questions:
| gold in top 5 | n | abstain | correct | partial | wrong |
| all | 122 | 1 | 109 | 7 | 5 |
| some | 92 | 14 | 27 | 32 | 19 |
| none | 37 | 32 | 1 | 3 | 1 |
Abstained or wrong: 72, of which 6 with all gold in context (model side) and 66 with part or none of it (retrieval side). With all gold present the model is correct 0.89 of the time; with none present it abstains 0.86 of the time, which is the right behaviour.
Where the 285 gold chunks missing from the top 5 are: rank 6-10 after rerank 57 (20%); rank 11-20 in the pool 23 (8%); outside the pool but in fused top 50 66 (23%); beyond fused 50, found deeper by one retriever 125 (44%); not found at depth 200 14 (5%).
All gold chunks inside the first k after rerank: k=5 0.49, k=7 0.53, k=10 0.57, k=20 0.59 (the pool is 20, so 0.59 is its ceiling). Ceiling for any pool built from the top N of BM25 or dense: N=20 0.65, N=50 0.75, N=100 0.87, N=200 0.96.
Reading: the bottleneck is retrieval recall for questions that need several clauses, not the model or the prompt. More context alone (top-10) is capped at 0.57; the far chunks sit beyond the current pool and fused depth. Caveat: "all gold" is strict; 27 of the 92 partly covered questions were still answered correctly.

### Retrieval sensitivity: pre-registration (before any result)
Questions: dev only, 251 answerable. Grid fixed in advance (no search beyond it): pool in {20 (current), 50}; fused depth in {50 (current), 100, 200} once the code exposes it. RRF k0 stays 60 in this round. Reranker: bge-reranker-v2-m3 unchanged.
Measures (from the trace): full@5, full@10 (all gold chunks within the first k after rerank), any@5 (at least one gold chunk in the top 5 = all + some), reranker seconds per question.
A configuration becomes a CANDIDATE only if (1) full@10 is at least 5 points above the current 0.57, AND (2) any@5 falls by no more than 1 point, AND (3) reranking time per question is under 3x the current one. Nothing is adopted from the trace alone: a candidate then needs one batched answer run on dev (top-5 and top-10) judged under the Run 15 style rules: no more than 3 baseline regressions, trap abstain of at least 0.80, faithfulness not lower than the current run. The test split is not touched.
Risk written down in advance: a bigger pool gives the reranker more near-duplicate and off-topic clauses, so trap questions may start to be answered; the trap rule above is the guard.


Amendment to the retrieval-sensitivity pre-registration (made before any result of the grid was seen; the pool=50, depth=50 trace had been run but not reported): the grid is extended to four runs, because the ceiling table shows that chunks at rank 51-200 of one retriever can only reach the reranker through a pool of about 100: A pool 50 / depth 50; B pool 50 / depth 100; C pool 100 / depth 100; D pool 100 / depth 200. RRF k0 stays 60. The "under 3x reranking time" rule is dropped for this screening round (a pool of 100 costs about 5x the current pool by construction); time is reported, and decides only whether a candidate is affordable in the end-to-end run. The other two candidate rules and the end-to-end guard (baseline regressions, trap abstain >= 0.80, faithfulness) are unchanged.

### Retrieval sensitivity: result (dev, 251 answerable; traces only, no answers generated)
Baseline (pool 20, depth 50): full@5 0.49, full@10 0.57, any@5 0.853 (214 of 251).
| run | pool | depth | full@5 | full@10 | full@20 | full@50 | any@5 | seconds (this session) |
| A | 50 | 50 | 0.50 | 0.61 | 0.66 | 0.69 | 0.853 | 4302 |
| B | 50 | 100 | 0.49 | 0.61 | 0.66 | 0.70 | 0.857 | 4667 |
| C | 100 | 100 | 0.50 | 0.60 | 0.67 | 0.75 | 0.845 | 1997 |
| D | 100 | 200 | 0.50 | 0.61 | 0.67 | 0.75 | 0.837 | 6633 |
Registered rule: a run is a candidate only if full@10 is at least 5 points above 0.57 and any@5 falls by no more than 1 point. Result: full@10 gains are +4, +4, +3, +4: NO RUN IS A CANDIDATE. D also fails the any@5 rule (-1.6 points; the "none" group grows from 37 to 41 questions).
Times are not comparable between runs (C was faster than A with a pool twice as large; the laptop was not dedicated and A and B included a resume); they were a reporting item only.
Reading: the candidate pool is not the limit. Widening it lifts full@50 from 0.59 to 0.75 but full@10 only from 0.57 to 0.61, and full@5 not at all. The missing clauses are now inside the pool but the cross-encoder ranks them 11-50, because it scores each clause against the QUESTION and a definition, exclusion or table clause that completes the answer is not similar to it. Larger context is therefore the only cheap lever left: full@20 is 0.66-0.67 with a larger pool against 0.59 now.
Nothing is adopted; the frozen configuration (pool 20, depth 50, top 5) stays.

## Reranker comparison: pre-registration (before any result)
Why: after the retrieval sensitivity runs, the gap between "all gold within the first 50" (0.75 with pool 100) and "all gold within the first 10" (0.60) is about 15 points; it is the headroom of the reranking step. The current reranker (bge-reranker-v2-m3, 568M parameters, 512-token limit per pair) scores each clause against the question only.
Design: the SAME saved candidate pool (the 100 ids of `dev_v6_trace_p100_d100.jsonl`) for the 251 dev answerable questions is re-scored by Voyage rerank-2.5 and rerank-2.5-lite (API, multilingual, 32K context, instruction-following; public data only: the questions and the policy clauses are public). Same text field as the baseline (`embed_text`). Only the order inside the pool changes, so any difference is the reranker and not retrieval.
Baseline on that pool (current reranker): full@5 0.50, full@10 0.60, any@5 0.845 (212 of 251).
A reranker is a CANDIDATE only if (1) full@10 is at least 5 points above 0.60 (so 0.65 or more) AND (2) any@5 is not more than 1 point below 0.845 AND (3) it gains at least twice as many questions on full@10 as it loses (paired count). The cheaper tier (lite) is compared the same way.
Known confounds, written down now: the baseline truncates each pair at 512 tokens and Voyage does not (a long clause is judged in full), and the API model is a black box that can change without notice. If a Voyage model qualifies, it is a candidate only for a later end-to-end answer run; it is not adopted from this retrieval table, and the pipeline would then depend on a paid external service (pricing and availability to be weighed against an open model on a rented GPU).
Cost note: tokens are recorded per question; estimated cost is printed before any call (--dry-run). One key, no rotation (VOYAGE_API_KEY in .env; only the last 5 characters are ever printed).

Amendment (before any result; the Voyage smoke test returned HTTP 429): the person wants to use free quota only. Voyage without a payment method allows 3 requests and 10,000 tokens a minute, and one question's pool of 100 clauses is about 28,000 tokens (7.2M tokens for 251 questions), so it cannot run as designed (split into small calls it would take about 12 hours per model). The first candidate is therefore Cohere rerank-v3.5 on a free trial key (one call per question, 251 calls, about 10 rerank calls a minute, about 1,000 calls a month; trial keys are for development, not production). Voyage is deferred; it is only tried later if Cohere qualifies and a paid or throttled run is judged worth it. Design, pool, text field and the three candidate rules are unchanged. Extra confound: the test questions mix English and romanised Hindi (Hinglish); none of the API models is known to be good at romanised Hindi, and this comparison is the test of it.