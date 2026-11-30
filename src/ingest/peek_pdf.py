import re
import sys
import fitz  # PyMuPDF

path = sys.argv[1]
doc = fitz.open(path)
print(f"Pages: {len(doc)}\n")

if len(sys.argv) > 2:                      # show one specific page
    n = int(sys.argv[2])
    print(f"=== PAGE {n} ===")
    print(doc[n - 1].get_text())
else:                                      # default: page 1 + where "exclusion" appears
    print("=== PAGE 1 ===")
    print(doc[0].get_text())
    hits = [i + 1 for i, p in enumerate(doc) if re.search(r"exclusion", p.get_text(), re.I)]
    print("\nPages mentioning 'exclusion':", hits)
