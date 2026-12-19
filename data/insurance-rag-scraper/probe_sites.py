#!/usr/bin/env python3
"""Probe candidate FAQ sources: robots.txt rules + sitemap URLs that look like health-insurance FAQ pages."""
import gzip
import re
import sys
import urllib.request
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
SITES = [
    "https://www.starhealth.in", "https://www.nivabupa.com", "https://www.careinsurance.com",
    "https://www.hdfcergo.com", "https://www.icicilombard.com", "https://www.tataaig.com",
    "https://www.manipalcigna.com", "https://www.adityabirlacapital.com", "https://www.bajajallianz.com",
    "https://www.sbigeneral.in", "https://www.acko.com", "https://www.godigit.com",
    "https://www.policybazaar.com", "https://www.insurancedekho.com", "https://www.beshak.org",
    "https://policyholder.gov.in", "https://irdai.gov.in", "https://www.ditto.insure", "https://joinditto.in",
]
PAT = re.compile(r"health|mediclaim|faq", re.I)


def get(url, limit=8_000_000):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read(limit)
        if r.headers.get("Content-Encoding") == "gzip" or url.endswith(".gz"):
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        return raw.decode("utf-8", "ignore")


def probe(site):
    out = {"site": site}
    try:
        robots_txt = get(site + "/robots.txt")
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(robots_txt.splitlines())
        out["root_allowed"] = rp.can_fetch(UA, site + "/health-insurance")
        sitemaps = re.findall(r"(?im)^sitemap:\s*(\S+)", robots_txt) or [site + "/sitemap.xml"]
    except Exception as e:
        out["robots_err"] = str(e)[:80]
        sitemaps = [site + "/sitemap.xml"]
        rp = None
    urls = []
    seen = set()
    queue = sitemaps[:6]
    while queue and len(seen) < 25:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        try:
            xml = get(sm)
        except Exception:
            continue
        locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)
        if "<sitemapindex" in xml:
            queue += [l for l in locs if PAT.search(l) or "page" in l or "post" in l][:10] or locs[:5]
        else:
            urls += [l for l in locs if PAT.search(l)]
    if rp:
        urls = [u for u in urls if rp.can_fetch(UA, u)]
    out["n_health_urls"] = len(urls)
    out["sample"] = urls[:3]
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(probe, SITES):
            print(r, flush=True)
