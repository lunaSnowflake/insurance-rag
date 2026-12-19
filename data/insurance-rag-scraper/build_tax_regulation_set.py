#!/usr/bin/env python3
"""Build an Indian insurance TAX + REGULATION Q&A set.

Sources (both already permitted / used):
  * Beshak forum cache (beshak_cache.jsonl from scrape_beshak_forum.py) - all insurance types
  * money.stackexchange.com API - India-tagged questions that mention insurance

Output: ~/Downloads/insurance_tax_regulation_qa.csv
"""
import csv
import gzip
import html
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path.home() / "Downloads" / "insurance_tax_regulation_qa.csv"
TOP_ANSWERS = 3

TAX = re.compile(
    r"income[- ]?tax|\btax(es|ed|able|ation)?\b|\b80 ?c\b|\b80 ?ccc\b|\b80 ?d\b|10 ?\(?10 ?d\)?|\bgst\b|\bitr\b|"
    r"\btds\b|tax[- ](benefit|saving|exempt|deduction|rebate)|(new|old) tax regime|section 194", re.I)
REG = re.compile(
    r"\birdai?\b|ombudsman|regulat(or|ion|ory)|bima bharosa|\bigms\b|grievance|mis-?sell|free[- ]?look|moratorium|"
    r"guideline|circular|consumer (court|forum|commission)|insurance act|master circular|standard exclusion|"
    r"policyholder protection|cool(ing)?[- ]off|nomination|assignment|section 45|\bmwpa\b|married women", re.I)
INSURANCE = re.compile(
    r"insur|\blic\b|\bulips?\b|mediclaim|\b80 ?d\b|10 ?\(?10 ?d|annuity|endowment|money[- ]back|"
    r"term (plan|cover|policy)|life cover|irda|sum assured|maturity (amount|benefit)", re.I)


def topic(text):
    t = []
    if TAX.search(text):
        t.append("tax")
    if REG.search(text):
        t.append("regulation")
    return "; ".join(t)


def text_of(fragment):
    fragment = re.sub(r"<br\s*/?>|</p>|</li>", "\n", fragment or "")
    t = html.unescape(re.sub(r"<[^>]+>", " ", fragment))
    t = re.sub(r"[ \t\xa0]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def iso(d):
    for fmt in ("%d %b, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(d.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return d


def beshak_rows():
    health_urls = set()
    rows = []
    for line in (HERE / "beshak_cache.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r.get("answers"):
            continue
        tp = topic(r["title"] + " " + r["body"])
        if not tp:
            continue
        rows.append({
            "topic": tp,
            "source": "beshak_forum",
            "community": "beshak.org/forum",
            "id": r["url"].rstrip("/").split("/")[-1],
            "question_title": r["title"],
            "question_body": r["body"],
            "url": r["url"],
            "created_date": iso(r["date"]),
            "category": "; ".join(r["tags"]),
            "num_answers": len(r["answers"]),
            "also_in_health_file": "yes" if r.get("_keep") else "no",
            **{f"answer_{j+1}": a for j, a in enumerate(r["answers"][:TOP_ANSWERS])},
        })
    return rows


def se_api(path):
    req = urllib.request.Request("https://api.stackexchange.com/2.3" + path, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=40) as r:
        d = json.loads(gzip.decompress(r.read()))
    if d.get("backoff"):
        time.sleep(d["backoff"] + 1)
    return d


def stackexchange_rows():
    """All India-tagged questions on money.SE, filtered to ones about insurance with a tax/regulation angle."""
    qs, page = {}, 1
    while True:
        d = se_api(f"/questions?site=money&tagged=india&pagesize=100&page={page}&sort=creation&filter=withbody")
        for q in d["items"]:
            qs[q["question_id"]] = q
        if not d.get("has_more"):
            break
        page += 1
        time.sleep(0.4)
    print(f"  India-tagged questions on money.SE: {len(qs)}", flush=True)
    keep = []
    for q in qs.values():
        text = html.unescape(q["title"]) + " " + text_of(q.get("body"))
        tags = " ".join(q.get("tags", []))
        if q.get("answer_count", 0) < 1:
            continue
        title = html.unescape(q["title"])
        body_hits = len(INSURANCE.findall(text_of(q.get("body"))))
        if not (INSURANCE.search(title) or "insurance" in tags):
            continue
        tp = topic(text + " " + tags.replace("-", " "))
        if tp:
            keep.append((q, tp, text))
    rows = []
    for q, tp, _ in keep:
        ans = se_api(f"/questions/{q['question_id']}/answers?site=money&sort=votes&filter=withbody")["items"]
        time.sleep(0.3)
        rows.append({
            "topic": tp,
            "source": "stackexchange",
            "community": "money.stackexchange.com",
            "id": q["question_id"],
            "question_title": html.unescape(q["title"]),
            "question_body": text_of(q.get("body")),
            "url": q["link"],
            "created_date": datetime.fromtimestamp(q["creation_date"], timezone.utc).date().isoformat(),
            "category": ";".join(q.get("tags", [])),
            "num_answers": q["answer_count"],
            "also_in_health_file": "no",
            **{f"answer_{j+1}": text_of(a["body"]) for j, a in enumerate(ans[:TOP_ANSWERS])},
        })
    return rows


def main():
    rows = beshak_rows()
    print(f"Beshak: {len(rows)}", flush=True)
    se = stackexchange_rows()
    print(f"Stack Exchange: {len(se)}", flush=True)
    rows += se
    cols = ["topic", "source", "community", "id", "question_title", "question_body", "url", "created_date",
            "category", "num_answers", "also_in_health_file"] + [f"answer_{j}" for j in range(1, TOP_ANSWERS + 1)]
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
