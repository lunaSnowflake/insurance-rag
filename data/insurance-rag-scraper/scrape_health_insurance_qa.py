#!/usr/bin/env python3
"""Collect Indian health-insurance questions (with top answers) from Reddit + Stack Exchange.

Uses only the official Reddit Data API (OAuth, app-only) and the public Stack Exchange API.
Credentials are read from .env next to this script:
    REDDIT_CLIENT_ID=...
    REDDIT_CLIENT_SECRET=...
    REDDIT_USERNAME=...

Output: ~/Downloads/health_insurance_india_qa.csv
Stdlib only (no pip installs needed).
"""
import base64
import csv
import gzip
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path.home() / "Downloads" / "health_insurance_india_qa.csv"
TARGET = 350          # collect a little over 300 so filtering leaves headroom
TOP_ANSWERS = 3
REQ_DELAY = 0.8       # seconds between Reddit calls (free tier: 100/min)

SUBREDDITS = [
    "InsuranceIndia",
    "personalfinanceindia",
    "IndiaInvestments",
    "FIREIndia",
    "india",
    "bangalore",
    "mumbai",
    "delhi",
]
QUERIES = [
    "health insurance", "mediclaim", "cashless claim", "claim rejected health",
    "pre-existing disease", "waiting period", "super top up", "room rent limit",
    "co-payment", "porting health insurance", "family floater", "parents health insurance",
    "maternity cover", "OPD cover", "corporate health insurance", "reimbursement claim",
    "Star Health", "Niva Bupa", "Care Health", "HDFC Ergo health", "ICICI Lombard health",
    "Aditya Birla health", "Tata AIG health", "ManipalCigna",
]
HEALTH_RE = re.compile(
    r"health|medi ?claim|hospital|cashless|pre-?existing|\bPED\b|waiting period|top[- ]?up|"
    r"room rent|co-?pay|\bOPD\b|maternity|floater|star health|niva|bupa|care health|"
    r"manipal ?cigna|aditya birla|\bTPA\b|surgery|insur.*(parents|mother|father)",
    re.I,
)
QUESTION_RE = re.compile(r"\?|^(how|what|which|why|should|can|is|are|does|do|any|need|help|advice)\b", re.I)


def load_env():
    env = {}
    p = HERE / ".env"
    if not p.exists():
        sys.exit(f"Missing {p}. Create it with REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USERNAME.")
    for line in p.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USERNAME"):
        if not env.get(k):
            sys.exit(f"{k} missing in .env")
    return env


def http(url, headers=None, data=None):
    req = urllib.request.Request(url, headers=headers or {}, data=data)
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw)


class Reddit:
    def __init__(self, env):
        self.ua = f"script:health-insurance-qa:v0.1 (by /u/{env['REDDIT_USERNAME']})"
        auth = base64.b64encode(f"{env['REDDIT_CLIENT_ID']}:{env['REDDIT_CLIENT_SECRET']}".encode()).decode()
        tok = http(
            "https://www.reddit.com/api/v1/access_token",
            headers={"Authorization": f"Basic {auth}", "User-Agent": self.ua},
            data=b"grant_type=client_credentials",
        )
        if "access_token" not in tok:
            sys.exit(f"Reddit auth failed: {tok}")
        self.headers = {"Authorization": f"bearer {tok['access_token']}", "User-Agent": self.ua}

    def get(self, path, **params):
        time.sleep(REQ_DELAY)
        url = "https://oauth.reddit.com" + path + "?" + urllib.parse.urlencode({**params, "raw_json": 1})
        for attempt in range(3):
            try:
                return http(url, self.headers)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"rate-limited: {url}")


def clean(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def is_candidate(p):
    if p.get("removed_by_category") or p.get("over_18"):
        return False
    if not p.get("is_self") or p.get("num_comments", 0) < 1:
        return False
    body = p.get("selftext", "")
    if body in ("[removed]", "[deleted]"):
        return False
    text = f"{p['title']} {body}"
    return bool(HEALTH_RE.search(text)) and bool(QUESTION_RE.search(p["title"]) or "?" in body)


def top_comments(rd, post_id, k=TOP_ANSWERS):
    data = rd.get(f"/comments/{post_id}", limit=20, sort="top", depth=1)
    out = []
    for c in data[1]["data"]["children"]:
        d = c.get("data", {})
        if c.get("kind") != "t1" or d.get("stickied"):
            continue
        body = d.get("body", "")
        if body in ("[removed]", "[deleted]") or d.get("author") == "AutoModerator":
            continue
        out.append((clean(body), d.get("score", 0)))
        if len(out) >= k:
            break
    return out


def reddit_rows(env):
    rd = Reddit(env)
    posts = {}
    for sub in SUBREDDITS:
        for q in QUERIES:
            if len(posts) >= TARGET * 1.3:
                break
            after = None
            for _ in range(2):  # up to 200 results per query
                params = dict(q=q, restrict_sr=1, limit=100, sort="relevance", t="all", type="link")
                if after:
                    params["after"] = after
                res = rd.get(f"/r/{sub}/search", **params)["data"]
                for ch in res["children"]:
                    p = ch["data"]
                    if p["id"] not in posts and is_candidate(p):
                        posts[p["id"]] = p
                after = res.get("after")
                if not after:
                    break
            print(f"  r/{sub} '{q}': {len(posts)} candidates", flush=True)
    # Prefer posts with more discussion, then fetch answers.
    ranked = sorted(posts.values(), key=lambda p: (p["num_comments"], p["score"]), reverse=True)[:TARGET]
    rows = []
    for i, p in enumerate(ranked, 1):
        answers = top_comments(rd, p["id"])
        if not answers:
            continue
        rows.append({
            "source": "reddit",
            "community": f"r/{p['subreddit']}",
            "id": p["id"],
            "question_title": clean(p["title"]),
            "question_body": clean(p.get("selftext")),
            "url": "https://www.reddit.com" + p["permalink"],
            "created_date": datetime.fromtimestamp(p["created_utc"], timezone.utc).date().isoformat(),
            "question_score": p["score"],
            "num_answers": p["num_comments"],
            "flair": p.get("link_flair_text") or "",
            **{f"answer_{j+1}": a for j, (a, _) in enumerate(answers)},
            **{f"answer_{j+1}_score": s for j, (_, s) in enumerate(answers)},
        })
        if i % 25 == 0:
            print(f"  answers fetched for {i}/{len(ranked)}", flush=True)
    return rows


def stackexchange_rows():
    base = "https://api.stackexchange.com/2.3"
    qs = http(f"{base}/search/advanced?site=money&tagged=health-insurance;india&pagesize=100&filter=withbody")
    rows = []
    for q in qs.get("items", []):
        ans = http(f"{base}/questions/{q['question_id']}/answers?site=money&sort=votes&filter=withbody").get("items", [])
        strip = lambda h: clean(re.sub(r"<[^>]+>", " ", h or ""))
        rows.append({
            "source": "stackexchange",
            "community": "money.stackexchange.com",
            "id": q["question_id"],
            "question_title": clean(q["title"]),
            "question_body": strip(q.get("body")),
            "url": q["link"],
            "created_date": datetime.fromtimestamp(q["creation_date"], timezone.utc).date().isoformat(),
            "question_score": q["score"],
            "num_answers": q["answer_count"],
            "flair": ";".join(q.get("tags", [])),
            **{f"answer_{j+1}": strip(a["body"]) for j, a in enumerate(ans[:TOP_ANSWERS])},
            **{f"answer_{j+1}_score": a["score"] for j, a in enumerate(ans[:TOP_ANSWERS])},
        })
        time.sleep(0.3)
    return rows


def main():
    env = load_env()
    print("Stack Exchange…", flush=True)
    rows = stackexchange_rows()
    print(f"  {len(rows)} questions", flush=True)
    print("Reddit…", flush=True)
    rows += reddit_rows(env)
    cols = ["source", "community", "id", "question_title", "question_body", "url", "created_date",
            "question_score", "num_answers", "flair"]
    for j in range(1, TOP_ANSWERS + 1):
        cols += [f"answer_{j}", f"answer_{j}_score"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} questions -> {OUT}")


if __name__ == "__main__":
    main()
