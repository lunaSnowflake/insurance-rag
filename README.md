```python3 -m venv venv```
```source venv/bin/activate```

## Check sources present
```python3 src/ingest/validate_manifest.py --match-orphans --apply --fill-hashes```

## Parse PDF Sample
```pip3 install pymupdf```
```python3 src/ingest/peek_pdf.py data/raw/policies/niva-bupa/ReAssure30_Policy_Wordings.pdf```
```python3 src/ingest/peek_pdf.py data/raw/policies/niva-bupa/ReAssure30_Policy_Wordings.pdf 30```

## Chucker
```python3 src/ingest/clause_splitter.py data/raw/policies/icici-lombard/complete-health-insurance.pdf --doc-id icici-chi-pw --debug | grep -E "^(Pages|Tables|Side|Exclusion|Rejected|Gaps)|table p"```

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

