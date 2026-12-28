"""Search trusted web sources on a knowledge-base miss and add clean passages to the live cache.

Search tiers: 1 = ddgs (no key), 2 = Wikipedia API (no key), 3 = Tavily (only if TAVILY_API_KEY is set).
Six gates before anything is saved: blocklist/allowlist, fetch + quality, dedupe, injection scrub
(inside LiveCache.ingest_document), C1 chunking, and caps. Returns a WebIngestReceipt dict.
Every network failure is caught: the agent then simply answers from what it already has.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from live_guards import canonical_url, classify_url, host_of, quality_problem

USER_AGENT = "FactCheckRAG-LiveDemo/2.6 (student research demo; contact via project team)"
WIKI_API = "https://en.wikipedia.org/w/api.php"


def load_domain_config(path: Path) -> Dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("allowlist_domains", "blocklist_domains"):
        cfg[key] = [d.lower().lstrip(".") for d in cfg.get(key, [])]
    return cfg


def empty_receipt() -> Dict[str, Any]:
    return {"provider_used": "none", "providers_tried": [], "query": "", "urls_checked": 0, "urls_rejected_untrusted": [],
            "urls_rejected_blocklist": [], "urls_rejected_quality": [], "urls_duplicate": [], "urls_ingested": [],
            "doc_ids_ingested": [], "chunks_added": 0, "web_ms": 0.0, "error": None}


def http_get(url: str, timeout: float) -> Tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - https URLs from search results only
        raw = r.read(3_000_000)
        charset = r.headers.get_content_charset() or "utf-8"
        return int(r.status), raw.decode(charset, "replace")


class _TextOnly(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []
        self.depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self.SKIP:
            self.depth += 1
        self._in_title = tag == "title"

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        if tag in ("p", "div", "li", "h1", "h2", "h3"):
            self.parts.append("\n")
        self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self.depth:
            self.parts.append(data)


def extract_article(html: str, url: str) -> Dict[str, Any]:
    """trafilatura when installed (clean main text + metadata); a plain HTML fallback otherwise."""
    try:
        import trafilatura  # type: ignore

        doc = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False, include_tables=False)
        if doc is not None:
            d = doc.as_dict() if hasattr(doc, "as_dict") else dict(doc)
            return {"text": d.get("text") or "", "title": d.get("title") or "", "publisher": d.get("sitename") or host_of(url),
                    "publish_date": d.get("date") or "unknown", "extractor": "trafilatura"}
    except ImportError:
        pass
    p = _TextOnly()
    p.feed(html)
    text = re.sub(r"[ \t]+", " ", "".join(p.parts))
    text = "\n".join(line.strip() for line in text.splitlines() if len(line.strip()) > 40)
    return {"text": text, "title": p.title.strip(), "publisher": host_of(url), "publish_date": "unknown", "extractor": "html_fallback"}


# ------------------------------------------------------------------ search tiers
def search_ddgs(query: str, n: int) -> List[Dict[str, str]]:
    from ddgs import DDGS  # type: ignore

    # Not "wt-wt": ddgs turns its second half into a language and queries wt.wikipedia.org, which does not exist.
    hits = DDGS(timeout=4).text(query, region="us-en", max_results=n) or []
    return [{"url": h.get("href") or h.get("url") or "", "title": h.get("title", ""), "snippet": h.get("body", "")} for h in hits]


def search_wikipedia(query: str, n: int, timeout: float) -> List[Dict[str, str]]:
    qs = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": min(n, 5), "format": "json"})
    _, body = http_get(f"{WIKI_API}?{qs}", timeout)
    out = []
    for h in json.loads(body).get("query", {}).get("search", []):
        title = h.get("title", "")
        out.append({"url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")), "title": title,
                    "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", "")), "wiki_title": title})
    return out


def wikipedia_extract(title: str, timeout: float) -> Dict[str, Any]:
    """Plain-text article from the Wikipedia API (no HTML scraping needed)."""
    qs = urllib.parse.urlencode({"action": "query", "prop": "extracts|info", "explaintext": 1, "redirects": 1,
                                 "inprop": "url", "titles": title, "format": "json"})
    _, body = http_get(f"{WIKI_API}?{qs}", timeout)
    pages = json.loads(body).get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {}) if pages else {}
    return {"text": page.get("extract", "") or "", "title": page.get("title", title), "publisher": "Wikipedia",
            "publish_date": (page.get("touched") or "unknown")[:10], "extractor": "wikipedia_api"}


def search_tavily(query: str, n: int, timeout: float) -> List[Dict[str, str]]:
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        return []
    req = urllib.request.Request("https://api.tavily.com/search", method="POST",
                                 data=json.dumps({"query": query, "max_results": n, "search_depth": "basic"}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        data = json.loads(r.read().decode("utf-8", "replace"))
    return [{"url": h.get("url", ""), "title": h.get("title", ""), "snippet": h.get("content", "")} for h in data.get("results", [])]


# ------------------------------------------------------------------ main entry
class WebIngestor:
    def __init__(self, cache: Any, domain_cfg: Dict[str, Any], frozen_urls: Optional[set] = None,
                 fetch: Callable[[str, float], Tuple[int, str]] = http_get,
                 searchers: Optional[List[Tuple[str, Callable[[str, int], List[Dict[str, str]]]]]] = None,
                 wiki_extract: Callable[[str, float], Dict[str, Any]] = wikipedia_extract) -> None:
        self.cache = cache
        self.cfg = domain_cfg
        self.lim = {"max_search_results": 8, "max_ingested_articles": 3, "per_url_timeout_s": 6, "total_web_budget_s": 15,
                    "min_chars": 300, "max_chars": 15000, **domain_cfg.get("limits", {})}
        self.frozen_urls = {canonical_url(u) for u in (frozen_urls or set()) if u}
        self.fetch = fetch
        self.wiki_extract = wiki_extract
        t = float(self.lim["per_url_timeout_s"])
        self.searchers = searchers if searchers is not None else [
            ("ddgs", lambda q, n: search_ddgs(q, n)),
            ("wikipedia", lambda q, n: search_wikipedia(q, n, t)),
        ]
        if searchers is None and os.environ.get("TAVILY_API_KEY", "").strip():
            self.searchers.append(("tavily", lambda q, n: search_tavily(q, n, t)))

    def run(self, query: str, trusted_only: bool = True) -> Dict[str, Any]:
        rec = empty_receipt()
        rec["query"] = query
        t0 = time.perf_counter()
        budget = float(self.lim["total_web_budget_s"])
        if os.environ.get("LIVE_WEB_ENABLED", "1") == "0":
            rec["error"] = "web disabled (LIVE_WEB_ENABLED=0)"
            return rec
        errors: List[str] = []
        pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="web")
        try:
            for attempt in range(2):  # a second round only when the first found nothing because of errors
                if budget - (time.perf_counter() - t0) < 3.0:
                    break
                failed = self._search_round(pool, query, trusted_only, rec, errors, t0, budget)
                if rec["urls_ingested"] or rec["urls_duplicate"] or not failed:
                    break
            if not rec["urls_ingested"] and not rec["urls_duplicate"] and errors:
                rec["error"] = "; ".join(dict.fromkeys(errors))[:500]
        except Exception as exc:  # never let the web path crash the agent
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)  # never wait for a stalled request
        rec["web_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return rec

    def _search_round(self, pool: ThreadPoolExecutor, query: str, trusted_only: bool, rec: Dict[str, Any],
                      errors: List[str], t0: float, budget: float) -> bool:
        """Try the tiers in order. Tiers 1 and 2 are free, so they are queried at the same time and tier 2 is
        ready if tier 1 fails; a keyed tier 3 is called only when needed. Returns True if any tier errored."""
        n = int(self.lim["max_search_results"])
        started: Dict[str, Future] = {name: pool.submit(fn, query, n) for name, fn in self.searchers[:2]}
        failed = False
        for name, fn in self.searchers:
            remaining = budget - (time.perf_counter() - t0)
            if remaining < 1.0:
                break
            try:
                hits = (started.get(name) or pool.submit(fn, query, n)).result(timeout=remaining)
            except ImportError:
                errors.append(f"{name}: package not installed")
                continue
            except Exception as exc:  # rate limit, timeout, no network
                errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
                failed = True
                continue
            if name not in rec["providers_tried"]:
                rec["providers_tried"].append(name)
            usable = self._gate_urls(hits, trusted_only, rec)
            if not usable:
                continue
            rec["provider_used"] = name
            self._ingest(pool, usable, rec, t0, budget)
            if rec["urls_ingested"] or rec["urls_duplicate"]:
                break
        return failed

    def _gate_urls(self, hits: List[Dict[str, str]], trusted_only: bool, rec: Dict[str, Any]) -> List[Dict[str, str]]:
        seen, usable = set(), []
        for h in hits:
            url = h.get("url") or ""
            if not url.startswith(("http://", "https://")):
                continue
            canon = canonical_url(url)
            if canon in seen:
                continue
            seen.add(canon)
            rec["urls_checked"] += 1
            verdict = classify_url(url, self.cfg, trusted_only)
            if verdict == "blocked":
                rec["urls_rejected_blocklist"].append(host_of(url))
            elif verdict == "untrusted":
                rec["urls_rejected_untrusted"].append(host_of(url))
            elif canon in self.frozen_urls:
                rec["urls_duplicate"].append(url + " (already in kb_v1)")
            else:
                usable.append(h)
        return usable

    def _download(self, h: Dict[str, str], timeout: float) -> Tuple[int, Any]:
        """Network part only, safe to run in a worker thread."""
        if h.get("wiki_title"):
            return 200, self.wiki_extract(h["wiki_title"], timeout)
        return self.fetch(h["url"], timeout)

    def _ingest(self, pool: ThreadPoolExecutor, hits: List[Dict[str, str]], rec: Dict[str, Any], t0: float, budget: float) -> None:
        """Download the pages at the same time, then gate and save them one by one in search order."""
        per = min(float(self.lim["per_url_timeout_s"]), max(1.0, budget - (time.perf_counter() - t0)))
        jobs = [(h, pool.submit(self._download, h, per)) for h in hits]
        for h, job in jobs:
            if len(rec["urls_ingested"]) >= int(self.lim["max_ingested_articles"]):
                break
            url = h["url"]
            remaining = budget - (time.perf_counter() - t0)
            if remaining <= 0 and not job.done():
                rec["urls_rejected_quality"].append(f"{host_of(url)} (budget_exhausted)")
                continue
            try:
                status, page = job.result(timeout=max(0.1, remaining))
                if status != 200:
                    rec["urls_rejected_quality"].append(f"{host_of(url)} (HTTP {status})")
                    continue
                art = page if h.get("wiki_title") else extract_article(page, url)
                art["url"] = url
            except Exception as exc:
                rec["urls_rejected_quality"].append(f"{host_of(url)} ({type(exc).__name__})")
                continue
            text = (art.get("text") or "")[: int(self.lim["max_chars"])]
            problem = quality_problem(text, int(self.lim["min_chars"]))
            if problem:
                rec["urls_rejected_quality"].append(f"{host_of(url)} ({problem})")
                continue
            art["text"] = text
            art["title"] = art.get("title") or h.get("title") or host_of(url)
            res = self.cache.ingest_document(art)
            if res["status"] == "added":
                rec["urls_ingested"].append(url)
                rec["doc_ids_ingested"].append(res["doc_id"])
                rec["chunks_added"] += int(res["chunks_added"])
            elif res["status"] == "duplicate":
                rec["urls_duplicate"].append(url)
            else:
                rec["urls_rejected_quality"].append(f"{host_of(url)} ({res['status']})")
