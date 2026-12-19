#!/usr/bin/env python3
"""Collect Indian health-insurance Q&A from the Beshak community forum (beshak.org/forum).

robots.txt on beshak.org allows all crawlers (and explicitly AI/research bots).
Fetches politely (1 request/second), server-rendered HTML only, stdlib only.

Also pulls the India-tagged health-insurance questions from money.stackexchange.com.
Output: ~/Downloads/health_insurance_india_qa.csv
"""
import csv
import html
import json
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) personal-research-script (health-insurance Q&A dataset)"
OUT = Path.home() / "Downloads" / "health_insurance_india_qa.csv"
HERE = Path(__file__).resolve().parent
CACHE = HERE / "beshak_cache.jsonl"
_nums = [a for a in sys.argv[1:] if a.isdigit()]
TARGET = int(_nums[0]) if _nums else 100_000   # default: no cap, take everything
ALL_THREADS = "--all" in sys.argv
DELAY = 1.0
TOP_ANSWERS = 3

HEALTH_SLUG = re.compile(
    r"health|mediclaim|hospital|top-?up|pre-?existing|\bped\b|waiting|cashless|room-rent|co-?pay|opd|maternity|"
    r"floater|parents|mother|father|senior|star|niva|bupa|care-|manipal|cigna|hdfc-ergo|icici-lombard|aditya|"
    r"activ|tata-aig|bajaj|digit|acko|reliance-health|sbi-health|tpa|surgery|disease|diabet|cancer|"
    r"critical-illness|portab|port-|claim", re.I)
NOT_HEALTH_SLUG = re.compile(r"term-?(plan|insurance|life)|lic-|endowment|ulip|life-insurance|travel|car-|bike-|motor", re.I)
HEALTH_TEXT = re.compile(
    r"health|medi ?claim|hospital|cashless|pre-?existing|\bPED\b|waiting period|top[- ]?up|room rent|co-?pay|"
    r"\bOPD\b|maternity|floater|\bTPA\b|surgery|optima|reassure|care supreme|activ ?one", re.I)


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", "ignore")


def text_of(fragment):
    fragment = re.sub(r"<br\s*/?>|</p>|</li>", "\n", fragment)
    t = html.unescape(re.sub(r"<[^>]+>", " ", fragment))
    t = re.sub(r"[ \t\xa0]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def blocks(h, cls):
    """Inner HTML of the prose div inside each <div class="{cls}">."""
    out = []
    for m in re.finditer(rf'<div class="{cls}"[^>]*><div class="prose[^"]*"[^>]*>(.*?)</div></div>', h, re.S):
        out.append(text_of(m.group(1)))
    return out


def parse(url, h):
    title = re.search(r"<title>(.*?)\s*\|\s*Forum</title>", h, re.S)
    title = html.unescape(title.group(1)).strip() if title else ""
    q = blocks(h, "question-content")
    answers = [a for a in blocks(h, "answer-content") if len(a) >= 80]  # drop "thanks" style replies
    tags = [text_of(t) for t in re.findall(r'<div class="tag-item"[^>]*>(.*?)</div>', h, re.S)]
    date = re.search(r'class="post-date-full"[^>]*>\s*([^<]+?)\s*<', h)
    return {
        "title": title,
        "body": q[0] if q else "",
        "tags": [t.lstrip("# ").strip() for t in tags if t],
        "date": date.group(1).strip() if date else "",
        "answers": answers,
        "url": url,
    }


def is_health(rec):
    tagtxt = " ".join(rec["tags"]).lower()
    if "health" in tagtxt or "parent" in tagtxt:
        return True
    if "term" in tagtxt or "life" in tagtxt:
        return False
    return bool(HEALTH_TEXT.search(rec["title"] + " " + rec["body"]))


def beshak_rows():
    sm = get("https://www.beshak.org/sitemap/forum-questions.xml")
    urls = re.findall(r"<loc>\s*([^<\s]+)", sm)
    urls = [u for u in urls if "/post/" in u]
    likely = [u for u in urls if HEALTH_SLUG.search(u.split("/post/")[1]) and not NOT_HEALTH_SLUG.search(u)]
    random.seed(42)
    random.shuffle(likely)  # spread across topics/years rather than sitemap order
    if ALL_THREADS:
        # Check every thread; the category tag on the page decides what is kept.
        # Likely-health slugs go first so a partial run is still useful.
        rest = [u for u in urls if u not in set(likely)]
        cands = likely + rest
    else:
        cands = likely
    print(f"{len(urls)} forum questions, {len(likely)} likely health, checking {len(cands)}", flush=True)

    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line)
            cache[r["url"]] = r
    kept = [r for r in cache.values() if r.get("_keep")]
    with CACHE.open("a") as cf:
        for i, u in enumerate(cands, 1):
            if len(kept) >= TARGET:
                break
            if u in cache:
                continue
            try:
                rec = parse(u, get(u))
            except Exception as e:
                print(f"  skip {u}: {e}", flush=True)
                time.sleep(DELAY * 3)
                continue
            rec["_keep"] = bool(rec["title"] and rec["answers"] and is_health(rec))
            cf.write(json.dumps(rec) + "\n")
            cf.flush()
            if rec["_keep"]:
                kept.append(rec)
            if i % 25 == 0:
                print(f"  fetched {i}, kept {len(kept)}", flush=True)
            time.sleep(DELAY)
    rows = []
    for r in kept[:TARGET]:
        rows.append({
            "source": "beshak_forum",
            "community": "beshak.org/forum",
            "id": r["url"].rstrip("/").split("/")[-1],
            "question_title": r["title"],
            "question_body": r["body"],
            "url": r["url"],
            "created_date": r["date"],
            "category": "; ".join(r["tags"]),
            "num_answers": len(r["answers"]),
            **{f"answer_{j+1}": a for j, a in enumerate(r["answers"][:TOP_ANSWERS])},
        })
    return rows


def stackexchange_rows():
    base = "https://api.stackexchange.com/2.3"

    def api(path):
        req = urllib.request.Request(base + path, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
        import gzip
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(gzip.decompress(r.read()))

    strip = lambda s: text_of(s or "")
    rows = []
    for q in api("/search/advanced?site=money&tagged=health-insurance;india&pagesize=100&filter=withbody").get("items", []):
        ans = api(f"/questions/{q['question_id']}/answers?site=money&sort=votes&filter=withbody").get("items", [])
        rows.append({
            "source": "stackexchange",
            "community": "money.stackexchange.com",
            "id": q["question_id"],
            "question_title": html.unescape(q["title"]),
            "question_body": strip(q.get("body")),
            "url": q["link"],
            "created_date": datetime.fromtimestamp(q["creation_date"], timezone.utc).date().isoformat(),
            "category": ";".join(q.get("tags", [])),
            "num_answers": q["answer_count"],
            **{f"answer_{j+1}": strip(a["body"]) for j, a in enumerate(ans[:TOP_ANSWERS])},
        })
        time.sleep(0.3)
    return rows


def main():
    rows = beshak_rows()
    print(f"Beshak: {len(rows)} health Q&A", flush=True)
    se = stackexchange_rows()
    print(f"Stack Exchange: {len(se)} Q&A", flush=True)
    rows += se
    cols = ["source", "community", "id", "question_title", "question_body", "url", "created_date",
            "category", "num_answers"] + [f"answer_{j}" for j in range(1, TOP_ANSWERS + 1)]
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel shows ₹ etc correctly
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} questions -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
