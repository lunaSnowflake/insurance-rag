```python3 -m venv venv```
```source venv/bin/activate```

## Check sources present
```python3 src/ingest/validate_manifest.py --match-orphans --apply --fill-hashes```

## Parse PDF Sample
```pip3 install pymupdf```
```python3 src/ingest/peek_pdf.py data/raw/policies/niva-bupa/ReAssure30_Policy_Wordings.pdf```
```python3 src/ingest/peek_pdf.py data/raw/policies/niva-bupa/ReAssure30_Policy_Wordings.pdf 30```

## Chuncker
```python3 src/ingest/clause_splitter.py data/raw/policies/icici-lombard/complete-health-insurance.pdf --doc-id icici-chi-pw --debug | grep -E "^(Pages|Tables|Side|Exclusion|Rejected|Gaps)|table p"```
## Chuncker Summary
```python3 src/ingest/clause_splitter.py data/raw/policies/niva-bupa/ReAssure30_Policy_Wordings.pdf --doc-id nb-reassure30-pw | grep -E "^(Pages|Letter|Tables|Side|Chunk size|UIN|WARNING|Exclusion|Rejected|Largest)"```

### check chunks
```
python3 -c "
import json
rs = [json.loads(l) for l in open('data/processed/nb-reassure30-pw.chunks.jsonl')]
for cid in ('nb-reassure30-pw:6.1.8#1', 'nb-reassure30-pw:6.1.8#2', 'nb-reassure30-pw:6.1.8#3'):
    r = next(r for r in rs if r['chunk_id'] == cid)
    print(r['section_path'], 'pages', r['page_start'], '-', r['page_end'])
    print(r['embed_text']); print('-' * 60)
"
```
```
python3 -c "
import json
rs = [json.loads(l) for l in open('data/processed/nb-reassure30-pw.chunks.jsonl')]
for cid in ('nb-reassure30-pw:6.1.8',):
    r = next(r for r in rs if r['chunk_id'] == cid)
    print(r['section_path'], 'pages', r['page_start'], '-', r['page_end'])
    print(r['embed_text']); print('-' * 60)
"
python3 -c "
import json
rs = [json.loads(l) for l in open('data/processed/nb-reassure30-pw.chunks.jsonl')]
for cid in ('nb-reassure30-pw:4.2.2',):
    r = next(r for r in rs if r['chunk_id'] == cid)
    print(r['section_path'], 'pages', r['page_start'], '-', r['page_end'])
    print(r['embed_text']); print('-' * 60)
"
```

## Test CLuase Splitter
```python3 tests/test_clause_splitter.py```

**What I learned from them**
Running header. Every page starts with Product Name: ReAssure 3.0: Product UIN: .... I’ll strip it, otherwise it pollutes every chunk and every embedding.
Hierarchical numbering. Clauses look like 2.1.33. (trailing dot, inconsistent spacing after it). This gives us the section_path metadata directly, for example 2 Definitions > 2.1 Standard Definitions > 2.1.33 Pre-existing Disease.
List markers are inconsistent. Sometimes b. Teaching Hospital... is on one line, but sometimes the marker sits alone (a. then the text on the next line). The same happens for top-level headings (1. then Preamble), so the splitter has to join marker-only lines to the next line.
Hard line wraps and stray spaces. Sentences break mid-line, with trailing spaces. I’ll normalize that before chunking.
Each definition is a natural chunk. Definitions are short, self-contained, and numbered, which is ideal for retrieval.


## Chunking result
ICICI
```python3 src/ingest/clause_splitter.py data/raw/policies/icici-lombard/complete-health-insurance.pdf --doc-id icici-chi-pw | grep -E "^(Pages|Letter|Tables|Side|Chunk size|UIN|WARNING|Exclusion|Rejected|Largest)"```
Pages: 30 | numbered clauses: 147 [outline mode] | chunks: 194 -> /Users/sain/insurance-rag/data/processed/icici-chi-pw.chunks.jsonl
Letter 'l' -> 'I' repairs: 21
Tables: 21 on 11 page(s): [5, 8, 9, 11, 18, 24, 25, 26, 27, 29, 30]
Side panels: 0 on 0 page(s)
Chunk size (approx tokens): min 5 | median 156 | max 346
UIN in PDF: ICIHLIP26052V092526
Exclusion codes found: Excl01, Excl02, Excl03, Excl04, Excl05, Excl06, Excl07, Excl08, Excl09, Excl10, Excl11, Excl12, Excl13, Excl14, Excl15, Excl16, Excl17, Excl18
Rejected heading-like lines: 41 | numbering gaps: 0   (use --debug to list)
Largest chunks: d.13.c-wellness-activities.2/terms-and-conditions-for-redemption-of-w#2 (346), d.13.c-wellness-activities.2/iii-ambulance-assistance#1 (346), f.i.10/the-policy-shall-ordinarily-be-renewable (346)
Chunk size (approx tokens): min 5 | p10 44 | median 156 | p90 327 | max 346   (limit 350)
Exclusion codes: 18 of 18 found | appear more than once: Excl02
Tables: 21 on 11 pages -> 23 chunks | without a title: 13 | without a header: 2
Side panels: 0 on 0 pages
Rejected heading-like lines: 41 | numbering gaps: 0 | l->I repairs: 21
Pages with no chunk (excluding near-blank pages): 0   OK

NIVA BUPA
```python3 src/ingest/clause_splitter.py data/raw/policies/niva-bupa/ReAssure30_Policy_Wordings.pdf --doc-id nb-reassure30-pw | grep -E "^(Pages|Letter|Tables|Side|Chunk size|UIN|WARNING|Exclusion|Rejected|Largest)"```
Pages: 62 | numbered clauses: 179 [numbered mode] | chunks: 238 -> /Users/sain/insurance-rag/data/processed/nb-reassure30-pw.chunks.jsonl
Letter 'l' -> 'I' repairs: 17
Tables: 32 on 27 page(s): [8, 10, 11, 12, 13, 14, 15, 16, 17, 20, 26, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 62]
Side panels: 10 on 7 page(s): [34, 35, 36, 37, 38, 39, 40]
Chunk size (approx tokens): min 15 | median 99 | max 345
UIN in PDF: NBHHLIP27059V022627
Exclusion codes found: Excl01, Excl02, Excl03, Excl04, Excl05, Excl06, Excl08, Excl09, Excl10, Excl11, Excl12, Excl13, Excl15, Excl16, Excl17, Excl18
Rejected heading-like lines: 48 | numbering gaps: 0   (use --debug to list)
Largest chunks: 4.7#2 (345), 5.1.2#1 (341), 4.53#1 (339)
Chunk size (approx tokens): min 15 | p10 32 | median 99 | p90 280 | max 345   (limit 350)
Exclusion codes: 16 of 18 found | not in this document: Excl07, Excl14 | appear more than once: Excl02
Tables: 32 on 27 pages -> 46 chunks | without a title: 14 | without a header: 5
Side panels: 10 on 7 pages
Rejected heading-like lines: 48 | numbering gaps: 0 | l->I repairs: 17
Pages with no chunk (excluding near-blank pages): 0   OK