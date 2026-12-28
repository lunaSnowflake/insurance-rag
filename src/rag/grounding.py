"""Number-grounding check: does every number in an answer appear in the text the answer cites?

A plain-Python guard, no LLM: free, instant, deterministic, so it can run on every live answer and does not need the judge.
It catches a model stating a figure the policy text does not contain (q066: "Noida Zone 6" where the excerpt has Noida in Zone 2).

What counts as the same number (policies write numbers differently from answers):
  * digits with or without separators: 10,00,000 = 1000000 = 10 lakh;  7.50 = 7.5;  8.0 = 8;  2% = 2
  * number words: "thirty six" / "thirty-six" = 36;  "fifteen" = 15;  hundred, thousand, lakh, crore
  * ordinals: 3rd = third = 3
  * a clause number such as 6.2.8 is ONE token, never 6, 2 and 8
  * month/year: an excerpt that says 36 months also grounds "3 years" (and the reverse)
Left out on purpose: citation markers like [2]; insurer and plan names (ReAssure 3.0); codes glued to letters (UIN
NBHHLIP27059V022627, V2); the words "one" and "first" in an ANSWER (too often not a figure). Numbers in the question are allowed,
since an answer may repeat what the user said ("5 hours"). Hindi number words are not read: Hinglish answers normally use digits.

What it cannot do: it checks that the number EXISTS somewhere in the cited text, not that it is attached to the right thing.
"Noida Zone 5" would pass if "5" appears anywhere in the excerpt. So it supports the judge; it does not replace it.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
       "tenth": 10, "eleventh": 11, "twelfth": 12}
MULT = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "lac": 100000, "crore": 10000000, "crores": 10000000}
AMBIGUOUS_IN_ANSWER = {"one", "first", "second"}      # "one of", "first", "second" are rarely a figure in prose
MONTH = {"month", "months", "mahine", "mahina"}
YEAR = {"year", "years", "saal", "sal", "yr", "yrs"}

CITE = re.compile(r"\[\s*\d+(?:\([a-z]\))?(?:\s*,\s*\d+(?:\([a-z]\))?)*\s*\]")   # [3], [1, 7], and [7(a)] (excerpt 7, clause (a))
# Answer-side only: text that looks like a number but is not a figure the answer states.
NOT_A_FIGURE = [
    re.compile(r"(?m)^[ \t]*\d+[.)][ \t]+"),                                          # list numbering: "1. Contact the insurer"
    re.compile(r"\b(?:those|these|the|both)\s+(?:two|three|four|five|six)\b", re.I),    # "those two plans": refers back, not a figure
    re.compile(r"\b[A-Za-z]{2,}-\d+\b"),                                               # names such as COVID-19
    re.compile(r"\bpages?\s+\d+\b", re.I),                                            # "page 22": where the clause sits
    re.compile(r"(?<![A-Za-z0-9])[a-z](?:\.[A-Za-z0-9]+)+"),                            # clause ids such as d.17.vi, f.i.8 (not "Rs.10")
]
ORDINAL_DIGITS = re.compile(r"(?<![A-Za-z0-9])(\d+)(?:st|nd|rd|th)(?![A-Za-z0-9])", re.I)
NUMBER = re.compile(r"(?<![A-Za-z0-9_])(?<!\d[.,])\d+(?:[.,]\d+)*(?![A-Za-z0-9_])")      # "Rs.10,000" is a number; the 2 in 6.2.8 is not
WORDS = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")


def _canon(tok):
    """'10,00,000' -> '1000000'; '7.50' -> '7.5'; '8.0' -> '8'; '6.2.8' stays '6.2.8' (a clause number)."""
    if tok.count(".") > 1:
        return tok
    t = tok.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{2,3})+", tok) or "," not in tok else tok.replace(",", ".")
    try:
        d = Decimal(t)
    except InvalidOperation:
        return tok
    return str(int(d)) if d == d.to_integral_value() else format(d.normalize(), "f")


def _words_to_values(text, answer_side):
    """Number words in running text -> [(value, unit_word_after, display)]. Handles 'thirty six', 'thirty-six', 'ten lakh'."""
    toks = [(m.group().lower(), m.start()) for m in WORDS.finditer(text)]
    out, i = [], 0
    while i < len(toks):
        w = toks[i][0].replace("-", " ")
        parts = w.split()
        val, used = None, 1
        if len(parts) == 2 and parts[0] in TENS and parts[1] in UNITS and 0 < UNITS[parts[1]] < 10:
            val = TENS[parts[0]] + UNITS[parts[1]]
        elif parts[0] in TENS:
            val = TENS[parts[0]]
            if i + 1 < len(toks) and toks[i + 1][0] in UNITS and 0 < UNITS[toks[i + 1][0]] < 10:
                val, used = val + UNITS[toks[i + 1][0]], 2
        elif parts[0] in UNITS:
            val = UNITS[parts[0]]
        elif parts[0] in ORD:
            val = ORD[parts[0]]
        if val is not None and answer_side and parts[0] in AMBIGUOUS_IN_ANSWER and used == 1:
            val = None
        if val is None:
            i += 1
            continue
        j = i + used
        if j < len(toks) and toks[j][0] in MULT:
            out.append((val * MULT[toks[j][0]], toks[j + 1][0] if j + 1 < len(toks) else "", f"{toks[i][0]} {toks[j][0]}"))
            i = j + 1
            continue
        out.append((val, toks[j][0] if j < len(toks) else "", toks[i][0]))
        i = j
    return out


def numbers(text, answer_side=False, ignore=()):
    """Return [(set_of_acceptable_canonical_values, display)] for each number in `text`."""
    t = CITE.sub(" ", text)
    if answer_side:
        for pat in NOT_A_FIGURE:
            t = pat.sub(" ", t)
    for name in sorted({s for s in ignore if s}, key=len, reverse=True):
        t = re.sub(re.escape(name), " ", t, flags=re.I)
    found = []
    for m in ORDINAL_DIGITS.finditer(t):
        found.append(({str(int(m.group(1)))}, m.group()))
    t2 = ORDINAL_DIGITS.sub(" ", t)
    toks = list(WORDS.finditer(t2))
    for m in NUMBER.finditer(t2):
        raw = m.group().rstrip(".,")
        alts = {_canon(raw)}
        after = re.match(r"\s*%?\s*([A-Za-z]+)", t2[m.end():])
        word = after.group(1).lower() if after else ""
        try:
            base = Decimal(_canon(raw))
        except InvalidOperation:
            base = None
        if base is not None and word in MULT:
            alts.add(str(int(base * MULT[word])) if (base * MULT[word]) == (base * MULT[word]).to_integral_value()
                     else format((base * MULT[word]).normalize(), "f"))
        if base is not None and base == base.to_integral_value():
            n = int(base)
            if word in YEAR:
                alts.add(f"{n * 12}")            # "3 years" is grounded by "36 months"
            if word in MONTH and n % 12 == 0:
                alts.add(f"{n // 12}")           # "36 months" is grounded by "3 years"
        found.append((alts, raw + (" " + word if word in set(MULT) | MONTH | YEAR else "")))
    for val, unit, disp in _words_to_values(t2, answer_side):
        alts = {str(val)}
        if unit in YEAR:
            alts.add(str(val * 12))
        if unit in MONTH and val % 12 == 0:
            alts.add(str(val // 12))
        found.append((alts, disp))
    return found


def ungrounded(answer, excerpts, question="", ignore=()):
    """Numbers in `answer` found in none of the `excerpts` (list of str) nor the question. Returns the display strings."""
    allowed = set()
    for ex in list(excerpts) + [question]:
        for alts, _ in numbers(ex, answer_side=False):
            allowed |= alts
    bad = []
    for alts, disp in numbers(answer, answer_side=True, ignore=ignore):
        if not (alts & allowed):
            bad.append(disp)
    return bad