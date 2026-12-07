# Hinglish Health-Insurance RAG: an evaluation-first project

A question-answering system over **public** Indian health-insurance documents (policy wordings and IRDAI regulations),
built so that every component earns its place with a number in an ablation table.
Customers ask in English, Hindi and Hinglish; answers must cite the clause, and the system must refuse when the
document does not say.

> Status: **retrieval stage in progress.** Ingestion and the retrieval ablation are done on a 30-question dev split.
> Generation, abstention, LLM-judge calibration and the serving layer are not built yet. Nothing here uses data
> from any employer; all sources are public (see `data/raw/sources.csv`).

## Why this project

Most RAG demos show a chat box and no evidence. This one starts from the evaluation: a hand-verified golden set,
fixed metrics, and one ablation row per design decision (chunking, retriever, embedding text, reranker, Hinglish
handling). If a component does not move a number, it does not ship.

## What exists today

| Stage | State |
|---|---|
| Layout-aware PDF ingestion (two structurally different insurers) | Done, 62 unit tests |
| Golden set (45 questions, human-verified) | Done for v0; ~10 author-written questions pending |
| Retrieval ablation: chunking x retriever x embedding text | Done on dev split (this README) |
| Reranker, Hinglish query rewrite | Next |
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

45 questions drafted from the real chunk text, phrased the way a customer would ask (not the policy's wording), then
**verified by hand against the PDFs**. Each has gold chunk id(s), a short reference answer, and tags.

| Type | Count | | Language | Count |
|---|---|---|---|---|
| lookup | 26 | | English | 36 |
| table | 7 | | Hinglish | 9 |
| no-answer | 5 | | | |
| definition / comparison / cross-clause | 3 / 3 / 1 | | | |

- **Dev / test split:** 34 dev, 11 test. Tuning uses dev only; test is untouched until final numbers.
- **No-answer questions** (e.g. claim settlement ratio, premium for a 35-year-old, COVID cover, which are absent from
  the wording) have no gold chunk; they are scored later on abstention, not on retrieval.
- Human verification caught a real error: two reference answers had drifted from "60 months" to "6 months" for the
  moratorium period. Both policies say sixty continuous months.
- Known limitation: 45 questions is a seed. A single question moves a dev score by 3.3 points. Target is 150-200.

## Metrics

**Used**
- **hit@k**: share of questions where a gold chunk is in the top k (k = 1, 3, 5, 10).
- **MRR**: mean of 1 / rank of the first gold chunk (rank 1 -> 1.0, rank 4 -> 0.25, not found -> 0).
- **recall@5**: share of a question's gold chunks found in the top 5 (matters for the 2-gold questions).
- **tok@5**: average size of the top-5 chunks, i.e. how much context the answer model must read per query.
- Reported per slice (type, language), not as one overall number.

**Planned for later stages:** faithfulness, answer correctness (LLM judge calibrated against hand labels), citation
accuracy, abstention quality (refusing no-answer questions without refusing answerable ones), latency and cost.

**Deliberately not used:** precision@k (capped when there are only 1-2 gold chunks), BLEU/ROUGE, uncalibrated
RAGAS-style scores, and a single overall accuracy.

## Retrieval ablation (dev split, 30 questions with gold, no-answer excluded)

Rows differ in one thing at a time. `fixed512` = the same text cut into 512-token windows with 10% overlap, ignoring
clause structure. `(ctx)` = the embedding model sees `embed_text` (breadcrumb + clause) instead of the bare clause.
BM25 always searches the bare text, so BM25 rows are identical with or without `(ctx)`.

| Row | hit@1 | hit@3 | hit@5 | hit@10 | recall@5 | MRR | tok@5 |
|---|---|---|---|---|---|---|---|
| fixed512 + BM25 | 0.43 | 0.50 | 0.57 | 0.80 | 0.55 | 0.51 | 510 |
| fixed512 + dense (BGE-M3) | 0.23 | 0.40 | 0.43 | 0.53 | 0.43 | 0.32 | 510 |
| fixed512 + hybrid (RRF) | 0.33 | 0.50 | 0.53 | 0.70 | 0.53 | 0.43 | 510 |
| clause + BM25 | 0.17 | 0.43 | 0.67 | 0.83 | 0.65 | 0.36 | 121 |
| clause + dense | 0.27 | 0.60 | 0.77 | 0.83 | 0.77 | 0.46 | 176 |
| clause + hybrid | 0.33 | 0.73 | 0.80 | 0.87 | 0.78 | 0.53 | 152 |
| clause(ctx) + dense | 0.50 | 0.70 | 0.80 | 0.87 | 0.78 | 0.62 | 180 |
| **clause(ctx) + hybrid** | **0.60** | **0.80** | **0.93** | **0.93** | **0.93** | **0.73** | 174 |

Best row by slice (clause(ctx) + hybrid, hit@5): lookup 0.95 (n=19), table 1.00 (n=5), definition 1.00 (n=3),
cross-clause 1.00 (n=1), comparison 0.50 (n=2); English 0.96 (n=24), Hinglish 0.83 (n=6).
Raw tables: `results/`.

### What this shows

1. **Clause-aware chunks beat fixed windows with dense and hybrid retrieval** (hit@5 0.93 vs 0.53) at about a third of
   the context (174 vs 510 tokens). A 512-token window mixes several topics, so its embedding is blurry; dense is
   *worse* than BM25 on fixed windows.
2. **Plain BM25 loses on customer wording.** Most BM25 misses are vocabulary gaps ("return my policy" vs "free look",
   "notice" vs "pre-authorization") and Hinglish. Dense retrieval fixes much of this.
3. **Hybrid > either alone** on clause chunks. Dense handles paraphrase; BM25 keeps exact tokens (numbers, codes).
4. **Embedding the breadcrumb helps** (hybrid MRR 0.53 -> 0.73, hit@1 0.33 -> 0.60). Likely cause: the breadcrumb
   carries the insurer and section, which disambiguates near-identical clauses across the two policies. This is a
   hypothesis; the per-question misses files are the place to confirm it.

### Caveats (read before quoting any number)

- **Small sample.** 30 dev questions; hit@5 differences of one question (0.03) are noise. Gains in hit@1/MRR are
  larger but still need the bigger golden set.
- **Fixed-chunk baseline is approximate.** It is cut from the clause chunks' cleaned text, not raw PDF text, so it
  gets some of our cleaning for free. A raw-PDF baseline is a TODO and should make the fixed rows slightly worse.
- **Fixed windows get generous credit.** A window counts as a hit for every clause it substantially covers, and a
  512-token window covers several. `tok@5` is reported next to hit@k for this reason.
- **BM25 tokenisation is English-only** (simple stop-list); Hinglish is not normalised. That is a known gap, not a
  finding about BM25.
- **Golden set authorship.** Questions were drafted by an AI assistant from the chunk text and then verified by the
  project author. The author-written questions will be tagged separately.
- **Alternative valid answers.** The Niva side-panel chunk `panel-p34-1` ("Free look is a 30 days period...") is a
  correct answer to q003 but is not in the gold list (the authoritative clause `6.1.1` is). Policy for such
  non-authoritative duplicates is undecided.

## How to read the `results/misses_*.jsonl` files

One line per (retrieval row, question) where **no gold chunk was in the top 5**.
`rr` = 1 / rank of the best gold chunk (0 means not in the top 10; 0.11 means rank 9; 0.17 means rank 6).
`top1` = the chunk the system ranked first instead. The useful question for each line: is `top1` plausible but wrong
(a retrieval/wording problem), a short generic "magnet" chunk (BM25 length bias, e.g. Niva `4.43 Health Vouchers`
for many Niva questions), or actually a valid answer the golden set did not list (a labelling problem)?

## Stack

Python, PyMuPDF (layout + tables), a small pure-Python BM25 (no external search dependency), BGE-M3 via
sentence-transformers (dense embeddings, cosine), reciprocal rank fusion (k0 = 60, depth 50).
Planned: bge-reranker-v2-m3, Postgres + pgvector, FastAPI, plain Python rather than LangChain/LlamaIndex, Gemini
embeddings as a comparison row, an answer LLM and a different judge LLM with pinned model names.

## Repo layout

```
data/raw/sources.csv        source documents, UINs, URLs (PDFs not committed)
data/eval/golden_set.*      45 verified questions (CSV for review, JSONL for code)
src/ingest/                 clause_splitter.py, layout.py, tables.py, peek_*.py (diagnostics)
src/eval/retrieval_eval.py  retrieval ablation harness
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
  --retrievers bm25 dense hybrid --embed-field embed_text \
  --out results/ablation_dev_v1_ctx.csv --misses results/misses_dev_v1_ctx.jsonl
```
Use `--embed-field text` for the non-contextual clause rows. The first dense run downloads BGE-M3 (~2 GB) and caches
embeddings under `.cache/`. Run `pytest` for the unit tests.

## Next

1. Author-written questions (~10) and grow the golden set toward 150-200; decide how to treat panel duplicates.
2. Raw-PDF fixed-chunk baseline and a stricter fixed-window hit rule.
3. Cross-encoder reranker (bge-reranker-v2-m3), then Hinglish query rewrite / normalisation.
4. Generation with clause citations and abstention; LLM judge calibrated against hand labels.
5. Serving layer (FastAPI, Docker, caching, latency and cost per query); final numbers on the untouched test split.
6. Try the pipeline on a third insurer before claiming it generalises.