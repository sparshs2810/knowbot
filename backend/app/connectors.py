"""Connectors that fetch knowledge from free public sources.

Every connector returns FetchedDoc objects that keep the source URL and license, so answers can cite them.
All HTTP goes through `Http`, which sends a descriptive User-Agent, rate-limits per host, retries on 429/5xx,
and (for the web crawler) honours robots.txt.
"""
from __future__ import annotations

import html
import json
import re
import time
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import unquote, urldefrag, urljoin, urlparse

import httpx
from defusedxml import ElementTree as ET

from .config import COURTLISTENER_TOKEN, USER_AGENT

WIKI_LICENSE = "CC BY-SA 4.0 (Wikipedia)"


@dataclass
class FetchedDoc:
    external_id: str
    title: str
    text: str
    url: str | None
    license: str
    meta: dict = field(default_factory=dict)


class Http:
    def __init__(self, min_interval: float = 0.5):
        # Long read timeout: Wikidata SPARQL and arXiv can take 30-60 s to answer.
        self.client = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=httpx.Timeout(120, connect=15), follow_redirects=True)
        self.min_interval = min_interval
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def _wait(self, url: str, interval: float | None) -> None:
        host = urlparse(url).netloc
        gap = (interval if interval is not None else self.min_interval) - (time.time() - self._last.get(host, 0))
        if gap > 0:
            time.sleep(gap)
        self._last[host] = time.time()

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, interval: float | None = None) -> httpx.Response:
        for attempt in range(5):
            self._wait(url, interval)
            r = self.client.get(url, params=params, headers=headers)
            if (r.status_code == 429 or r.status_code >= 500) and attempt < 4:
                retry = r.headers.get("Retry-After")
                time.sleep(min(120, float(retry)) if retry and retry.isdigit() else 5 * 2 ** attempt)  # 5, 10, 20, 40 s
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()
        return r

    def allowed(self, url: str) -> bool:
        """robots.txt check for crawling arbitrary sites. Unreachable robots.txt => allowed (standard behaviour)."""
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.client.get(f"{base}/robots.txt", timeout=10)
                if r.status_code in (401, 403):
                    rp.disallow_all = True
                elif r.status_code < 400:
                    rp.parse(r.text.splitlines())
                else:
                    rp.allow_all = True
            except Exception:
                rp.allow_all = True
            self._robots[base] = rp
        rp = self._robots[base]
        return rp.can_fetch(USER_AGENT, url)

    def crawl_delay(self, url: str) -> float | None:
        p = urlparse(url)
        rp = self._robots.get(f"{p.scheme}://{p.netloc}")
        try:
            d = rp.crawl_delay(USER_AGENT) if rp else None
        except Exception:
            d = None
        return float(d) if d else None


def strip_html(s: str | None) -> str:
    if not s:
        return ""
    s = re.sub(r"<\s*(br|/p|/li|/h\d)\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"[ \t]+", " ", html.unescape(s)).strip()


# ---------------------------------------------------------------- Wikipedia (general, science, history, tech, film, law)

WIKI_API = "https://en.wikipedia.org/w/api.php"
_WIKI_DROP = re.compile(r"\n==\s*(See also|References|External links|Further reading|Notes|Citations|Bibliography|Sources)\s*==.*",
                        re.S | re.I)


def _wiki_pages(http: Http, titles: list[str]) -> Iterator[FetchedDoc]:
    for i in range(0, len(titles), 1):  # extracts with explaintext return one full page per request
        r = http.get(WIKI_API, params={"action": "query", "prop": "extracts|info", "explaintext": 1, "inprop": "url",
                                       "titles": titles[i], "redirects": 1, "format": "json", "formatversion": 2})
        for p in r.json().get("query", {}).get("pages", []):
            if p.get("missing") or not p.get("extract"):
                continue
            text = _WIKI_DROP.sub("", p["extract"]).strip()
            text = re.sub(r"\n(={2,})\s*(.+?)\s*\1", lambda m: f"\n\n{m.group(2)}\n", text)
            yield FetchedDoc(external_id=f"wiki:{p['pageid']}", title=p["title"], text=text, url=p.get("fullurl"),
                             license=WIKI_LICENSE, meta={"revision": p.get("lastrevid")})


def wiki_search_titles(http: Http, query: str, limit: int) -> list[str]:
    r = http.get(WIKI_API, params={"action": "query", "list": "search", "srsearch": query, "srlimit": min(limit, 50),
                                   "format": "json", "formatversion": 2})
    return [s["title"] for s in r.json().get("query", {}).get("search", [])]


def wikipedia(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    titles = [t.strip() for t in cfg.get("titles", []) if t.strip()]
    if cfg.get("search"):
        titles += wiki_search_titles(http, cfg["search"], int(cfg.get("limit", 10)))
    if cfg.get("category"):
        r = http.get(WIKI_API, params={"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cfg['category']}",
                                       "cmtype": "page", "cmlimit": min(int(cfg.get("limit", 20)), 200), "format": "json"})
        titles += [m["title"] for m in r.json().get("query", {}).get("categorymembers", [])]
    titles = list(dict.fromkeys(titles))
    for n, t in enumerate(titles):
        report(n / max(1, len(titles)), f"Wikipedia: {t}")
        yield from _wiki_pages(http, [t])


# ---------------------------------------------------------------- Supreme Court: Oyez (no key) and CourtListener (free token)

def oyez(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    terms = [str(t) for t in cfg.get("terms", [])]
    limit = int(cfg.get("limit_per_term", 25))
    for ti, term in enumerate(terms):
        cases = http.get("https://api.oyez.org/cases", params={"filter": f"term:{term}", "per_page": limit}).json()
        for ci, c in enumerate(cases[:limit]):
            report((ti + ci / max(1, len(cases))) / max(1, len(terms)), f"Oyez {term}: {c.get('name')}")
            d = http.get(c["href"]).json()
            cite = d.get("citation") or {}
            cite_s = f"{cite.get('volume')} U.S. {cite.get('page')}" if cite.get("volume") and cite.get("page") else ""
            decided = next((e for e in d.get("timeline") or [] if e and e.get("event") == "Decided"), None)
            decided_s = datetime.fromtimestamp(decided["dates"][0], tz=timezone.utc).date().isoformat() if decided and decided.get("dates") else "unknown"
            votes = []
            for dec in d.get("decisions") or []:
                if dec.get("majority_vote") is not None:
                    votes.append(f"{dec.get('majority_vote')}-{dec.get('minority_vote')} ({dec.get('decision_type') or 'decision'}); "
                                 f"winning party: {dec.get('winning_party') or 'n/a'}")
            parts = [f"{d['name']} — U.S. Supreme Court case",
                     f"Docket: {d.get('docket_number')}. Term: {d.get('term')}. Decided: {decided_s}." + (f" Citation: {cite_s}." if cite_s else ""),
                     f"Lower court: {(d.get('lower_court') or {}).get('name', 'n/a')}."]
            if votes:
                parts.append("Decision: " + " | ".join(votes))
            for label, key in (("Facts of the case", "facts_of_the_case"), ("Question", "question"), ("Conclusion", "conclusion")):
                if d.get(key):
                    parts.append(f"{label}:\n{strip_html(d[key])}")
            web = f"https://www.oyez.org/cases/{d.get('term')}/{d.get('docket_number')}"
            yield FetchedDoc(external_id=f"oyez:{d['ID']}", title=d["name"], text="\n\n".join(parts), url=web,
                             license="CC BY-NC 4.0 (Oyez, oyez.org) — non-commercial use",
                             meta={"term": d.get("term"), "docket": d.get("docket_number"), "decided": decided_s, "justia_url": d.get("justia_url")})


def courtlistener(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    if not COURTLISTENER_TOKEN:
        raise RuntimeError("CourtListener needs a free API token. Create one at courtlistener.com (Profile > API) "
                           "and set COURTLISTENER_TOKEN in knowbot/.env, then restart the server.")
    hdr = {"Authorization": f"Token {COURTLISTENER_TOKEN}"}
    limit = int(cfg.get("limit", 10))
    r = http.get("https://www.courtlistener.com/api/rest/v4/search/", headers=hdr, interval=1.0,
                 params={"q": cfg.get("query", ""), "type": "o", "court": "scotus", "order_by": "score desc"})
    results = r.json().get("results", [])[:limit]
    for n, res in enumerate(results):
        report(n / max(1, len(results)), f"CourtListener: {res.get('caseName')}")
        for op in (res.get("opinions") or [])[:1]:
            o = http.get(f"https://www.courtlistener.com/api/rest/v4/opinions/{op['id']}/", headers=hdr, interval=1.0).json()
            body = o.get("plain_text") or strip_html(o.get("html_with_citations") or o.get("html") or "")
            if not body.strip():
                continue
            head = f"{res.get('caseName')} ({res.get('dateFiled')}). Citation: {', '.join(res.get('citation') or []) or 'n/a'}. Opinion type: {o.get('type')}."
            yield FetchedDoc(external_id=f"cl:{op['id']}", title=res.get("caseName") or f"Opinion {op['id']}",
                             text=f"{head}\n\n{body[:200_000]}", url=f"https://www.courtlistener.com{res.get('absolute_url', '')}",
                             license="Public domain (U.S. court opinion) via CourtListener / Free Law Project",
                             meta={"date_filed": res.get("dateFiled")})


# ---------------------------------------------------------------- Supreme Court of India: AWS Open Data (no key)
# Dataset "Indian Supreme Court Judgments" by Dattam Labs, CC-BY-4.0: judgments from the Supreme Court of India
# website (1950-present) with structured metadata (parquet per year) and the English judgment PDF.

INSC_BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"
INSC_LICENSE = "CC-BY-4.0 (Indian Supreme Court Judgments dataset, Dattam Labs; source: Supreme Court of India)"


def _insc_metadata(http: Http, year: int) -> list[dict]:
    import pyarrow.parquet as pq
    from .config import DATA_DIR
    cache = DATA_DIR / "cache" / "insc"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"metadata-{year}.parquet"
    if not path.exists() or time.time() - path.stat().st_mtime > 7 * 86400:  # refresh weekly; new judgments get added
        path.write_bytes(http.get(f"{INSC_BUCKET}/metadata/parquet/year={year}/metadata.parquet").content)
    cols = ["title", "petitioner", "respondent", "description", "judge", "author_judge", "citation", "case_id",
            "decision_date", "disposal_nature", "path", "nc_display"]
    return pq.read_table(path, columns=cols).to_pylist()


def _ddmmyyyy(s: str | None) -> str:
    try:
        return datetime.strptime(s or "", "%d-%m-%Y").date().isoformat()
    except ValueError:
        return s or "unknown"


def pdf_text(data: bytes, max_pages: int, ocr: str = "off") -> tuple[str, int]:
    """Extracts text from the first max_pages pages (OCR for scanned pages when ocr="auto"/"force").
    Top-level so it can run in a process pool."""
    from .ocr import pdf_pages
    # Runs in a process pool during bulk syncs: use the CPU engine there (one GPU model per process would not fit).
    pages, n = pdf_pages(data, max_pages, ocr, engine="rapidocr")
    return "\n".join(t for t, _ in pages), n


def _insc_doc(r: dict, year: int, body: str, n_pages: int, max_pages: int) -> FetchedDoc | None:
    if len(body.strip()) < 300:
        return None
    title = (r.get("title") or "").replace(" versus ", " v. ").strip() or r["path"]
    # The reported judgment's header lists the bench, e.g. "[Bela M. Trivedi and Satish Chandra Sharma,* JJ.]",
    # where * marks the author. Prefer it: the metadata "judge" field is a single bench member, not the author.
    m = re.search(r"\[([^\[\]]{3,200}?),?\s*(?:CJI|JJ?|C\.?J\.?)\.?\s*\]", body[:3000])
    bench, author = None, r.get("author_judge")
    if m:
        group = re.sub(r",\s*\*", "*,", m.group(1))  # "Karol,*" -> "Karol*,"
        parts = [p.strip() for p in re.split(r",|\band\b", group) if p.strip(" ,*")]
        bench = ", ".join(p.strip(" ,*") for p in parts)
        starred = [p.strip(" ,*") for p in parts if "*" in p]
        author = starred[0] if len(starred) == 1 else author
    judges = bench or (f"{r['judge']} (from listing metadata)" if r.get("judge") else "unknown")
    neutral = r.get("case_id") or (re.sub(r"^(\d{4})INSC(\d+)$", r"\1 INSC \2", r["nc_display"]) if r.get("nc_display") else None)
    head = (f"{title} — Supreme Court of India judgment\n"
            f"Citation: {r.get('citation') or 'n/a'}. Neutral citation: {neutral or 'n/a'}. "
            f"Decided: {_ddmmyyyy(r.get('decision_date'))}.\n"
            f"Bench / judge(s): {judges}." + (f" Author: {author}." if author else "") +
            (f" Disposal: {r['disposal_nature']}." if r.get("disposal_nature") else "") +
            (f"\nSummary: {r['description']}" if r.get("description") else "") +
            (f"\n(Only the first {max_pages} of {n_pages} pages are stored.)" if n_pages > max_pages else ""))
    return FetchedDoc(external_id=f"insc:{r['path']}", title=title, text=f"{head}\n\n{body[:150_000]}",
                      url=f"{INSC_BUCKET}/data/pdf/year={year}/english/{r['path']}_EN.pdf", license=INSC_LICENSE,
                      meta={"citation": r.get("citation"), "neutral_citation": neutral,
                            "decided": _ddmmyyyy(r.get("decision_date")), "year": year})


def _insc_archive_docs(http: Http, year: int, rows: list[dict], max_pages: int, workers: int,
                       report: Callable[[str], None], ocr: str = "off") -> Iterator[FetchedDoc]:
    """Bulk mode: download the year's English tar once, extract PDF text in parallel processes, then delete the tar."""
    import tarfile
    from concurrent.futures import ProcessPoolExecutor
    from .config import DATA_DIR
    wanted = {f"{r['path']}_EN.pdf": r for r in rows}
    tar_path = DATA_DIR / "cache" / "insc" / f"english-{year}.tar"
    tmp = tar_path.with_suffix(".part")
    report(f"{year}: downloading archive")
    with http.client.stream("GET", f"{INSC_BUCKET}/data/tar/year={year}/english/english.tar", timeout=httpx.Timeout(600, connect=30)) as resp:
        if resp.status_code == 404:
            return
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(tar_path)
    try:
        with tarfile.open(tar_path) as tf, ProcessPoolExecutor(max_workers=workers) as pool:
            batch: list[tuple[dict, bytes]] = []

            def run(batch):
                futs = [(r, pool.submit(pdf_text, data, max_pages, ocr)) for r, data in batch]
                for r, fut in futs:
                    try:
                        body, n_pages = fut.result(timeout=300)
                    except Exception:
                        continue
                    doc = _insc_doc(r, year, body, n_pages, max_pages)
                    if doc:
                        yield doc

            for member in tf:
                name = member.name.rsplit("/", 1)[-1]
                if not member.isfile() or name not in wanted:
                    continue
                batch.append((wanted[name], tf.extractfile(member).read()))
                if len(batch) >= workers * 4:
                    yield from run(batch)
                    batch = []
            yield from run(batch)
    finally:
        tar_path.unlink(missing_ok=True)  # ~10 GB in total across years; text is kept in SQLite


def indian_sc(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    """config: years (list, or "all" = 1950..this year), limit_per_year (0 = all), query, max_pages,
    bulk (download one archive per year instead of single PDFs), skip_ids (external ids already stored; set by sync),
    ocr ("off" default; "auto" = OCR scanned pages, and retry judgments that earlier had no usable text)."""
    import os
    years_cfg = cfg.get("years", [date.today().year - 1])
    years = list(range(1950, date.today().year + 1)) if years_cfg == "all" else [int(y) for y in years_cfg]
    limit = int(cfg.get("limit_per_year", 20))
    query = (cfg.get("query") or "").lower().split()
    max_pages = int(cfg.get("max_pages", 40))
    from .config import DATA_DIR
    unusable_path = DATA_DIR / "cache" / "insc" / "unusable.json"  # judgments without extractable English text
    unusable: set[str] = set(json.loads(unusable_path.read_text(encoding="utf-8"))) if unusable_path.exists() else set()
    ocr_mode = cfg.get("ocr") or "off"
    # With OCR on, judgments that had no usable text before are retried (they are usually scanned).
    skip = set(cfg.get("skip_ids") or []) | (set() if ocr_mode != "off" else {f"insc:{p}" for p in unusable})
    bulk = bool(cfg.get("bulk", False))
    workers = max(2, min(16, (os.cpu_count() or 4) // 2))

    # Read every year's metadata first so progress can be reported in judgments (not years) out of the real total.
    plan: list[tuple[int, list[dict]]] = []
    total = done = 0
    for yi, year in enumerate(years):
        report(0.0, f"Reading metadata {year} ({yi + 1}/{len(years)} years)")
        try:
            rows = [r for r in _insc_metadata(http, year) if r.get("path")]
        except httpx.HTTPStatusError:
            continue  # year not in the dataset yet
        if query:  # every query word must appear in parties/description/title
            rows = [r for r in rows if all(w in " ".join(str(r.get(k) or "") for k in ("title", "description", "petitioner", "respondent")).lower()
                                           for w in query)]
        rows.sort(key=lambda r: _ddmmyyyy(r.get("decision_date")), reverse=True)  # newest first
        if limit > 0:
            rows = rows[:limit]
        seen: set[str] = set()  # the metadata sometimes lists the same judgment twice
        rows = [r for r in rows if not (r["path"] in seen or seen.add(r["path"]))]
        total += len(rows)
        todo = [r for r in rows if f"insc:{r['path']}" not in skip]
        done += len(rows) - len(todo)
        if todo:
            plan.append((year, todo))

    def rep(msg: str, extra: int = 0) -> None:
        report((done + extra) / max(1, total), f"{done + extra:,} of {total:,} judgments · {msg}")

    for year, rows in plan:
        if bulk:
            n, got = 0, set()
            for n, doc in enumerate(_insc_archive_docs(http, year, rows, max_pages, workers, lambda m: rep(m), ocr_mode), start=1):
                rep(f"{year}: {doc.title[:50]}", n)
                got.add(doc.external_id)
                yield doc
            done += len(rows)  # includes judgments without usable English text
            # Remember judgments that had no usable English text so a resumed sync doesn't re-download the year for them.
            unusable |= {r["path"] for r in rows if f"insc:{r['path']}" not in got}
            unusable_path.parent.mkdir(parents=True, exist_ok=True)
            unusable_path.write_text(json.dumps(sorted(unusable)), encoding="utf-8")
            continue
        for n, r in enumerate(rows):
            rep(f"{year}: {(r.get('title') or '')[:60]}", n)
            try:
                data = http.get(f"{INSC_BUCKET}/data/pdf/year={year}/english/{r['path']}_EN.pdf", interval=0.3).content
            except Exception:
                continue  # some judgments have no English PDF
            doc = _insc_doc(r, year, *pdf_text(data, max_pages, ocr_mode), max_pages)
            if doc:
                yield doc
        done += len(rows)


# ---------------------------------------------------------------- Science & technology: arXiv

def arxiv(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    query = cfg.get("query") or "all:machine learning"
    if cfg.get("category"):
        query = f"cat:{cfg['category']} AND ({query})" if cfg.get("query") else f"cat:{cfg['category']}"
    r = http.get("https://export.arxiv.org/api/query", interval=3.0,  # arXiv asks for >= 3 s between calls
                 params={"search_query": query, "max_results": int(cfg.get("limit", 20)), "sortBy": cfg.get("sort", "relevance")})
    entries = ET.fromstring(r.text).findall("a:entry", ns)
    for n, e in enumerate(entries):
        title = " ".join((e.findtext("a:title", "", ns) or "").split())
        report(n / max(1, len(entries)), f"arXiv: {title[:60]}")
        abstract = " ".join((e.findtext("a:summary", "", ns) or "").split())
        authors = ", ".join(a.findtext("a:name", "", ns) for a in e.findall("a:author", ns))
        published = (e.findtext("a:published", "", ns) or "")[:10]
        aid = (e.findtext("a:id", "", ns) or "").rsplit("/abs/", 1)[-1]
        cats = ", ".join(c.get("term") for c in e.findall("a:category", ns))
        text = f"{title}\n\nAuthors: {authors}\nPublished: {published}\narXiv ID: {aid}\nCategories: {cats}\n\nAbstract:\n{abstract}"
        yield FetchedDoc(external_id=f"arxiv:{aid.split('v')[0]}", title=title, text=text, url=f"https://arxiv.org/abs/{aid}",
                         license="arXiv metadata (CC0); abstract © authors, shown via arXiv API", meta={"published": published})


# ---------------------------------------------------------------- Movies: Wikidata (CC0) + optional Wikipedia plot

FILM_SPARQL = """
SELECT ?film ?filmLabel (MIN(?date) AS ?released) ?article ?links
  (GROUP_CONCAT(DISTINCT ?dirLabel; separator=", ") AS ?directors)
  (GROUP_CONCAT(DISTINCT ?genreLabel; separator=", ") AS ?genres)
  (GROUP_CONCAT(DISTINCT ?castLabel; separator=", ") AS ?cast)
  (SAMPLE(?durationV) AS ?duration) (SAMPLE(?countryLabel) AS ?country)
WHERE {
  {  # inner query: pick the most widely covered films first (cheap), details are joined afterwards
    SELECT ?film ?article ?links (MIN(?d) AS ?date) WHERE {
      ?film wdt:P31 wd:Q11424; wdt:P577 ?d.%(country_filter)s
      FILTER(YEAR(?d) >= %(y0)d && YEAR(?d) <= %(y1)d)
      FILTER NOT EXISTS { ?film wdt:P577 ?earlier. FILTER(YEAR(?earlier) < %(y0)d) }  # skip re-releases of older films
      ?article schema:about ?film; schema:isPartOf <https://en.wikipedia.org/>.
      ?film wikibase:sitelinks ?links. FILTER(?links >= %(min_links)d)
    } GROUP BY ?film ?article ?links ORDER BY DESC(?links) LIMIT %(limit)d
  }
  OPTIONAL { ?film wdt:P57 ?dir. }
  OPTIONAL { ?film wdt:P136 ?genre. }
  OPTIONAL { ?film wdt:P161 ?castM. }
  OPTIONAL { ?film wdt:P2047 ?durationV. }
  OPTIONAL { ?film wdt:P495 ?c. }
  # Many items now only have a language-neutral "mul" label, so fall back en -> mul.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul".
    ?film rdfs:label ?filmLabel. ?dir rdfs:label ?dirLabel. ?genre rdfs:label ?genreLabel.
    ?castM rdfs:label ?castLabel. ?c rdfs:label ?countryLabel. }
}
GROUP BY ?film ?filmLabel ?article ?links
ORDER BY DESC(?links)
"""


def wikidata_films(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    y0, y1 = int(cfg.get("year_from", date.today().year - 1)), int(cfg.get("year_to", date.today().year))
    limit = int(cfg.get("limit", 30))
    country = str(cfg.get("country_qid") or "").strip()  # e.g. Q668 = India (country of origin, P495)
    if country and not re.fullmatch(r"Q\d+", country):
        raise ValueError("country_qid must be a Wikidata id like Q668")
    country_filter = f" ?film wdt:P495 wd:{country}." if country else ""
    # e.g. ["Q30"] drops US co-productions that list India as a co-producing country (Bridge of Spies, Real Steel).
    for ex in cfg.get("exclude_country_qids") or []:
        if not re.fullmatch(r"Q\d+", str(ex)):
            raise ValueError("exclude_country_qids must be Wikidata ids like Q30")
        country_filter += f" FILTER NOT EXISTS {{ ?film wdt:P495 wd:{ex}. }}"
    # Long ranges are queried one decade at a time (one big query times out on Wikidata, and per-decade limits give a
    # spread of old and new films instead of only the most famous recent ones). `limit` is then per decade.
    if cfg.get("per_decade"):
        windows = [(max(y0, d), min(y1, d + 9)) for d in range(y0 // 10 * 10, y1 + 1, 10)]
    else:
        windows = [(y0, y1)]
    rows = []
    for w0, w1 in windows:
        query = FILM_SPARQL % {"y0": w0, "y1": w1, "limit": limit, "min_links": int(cfg.get("min_sitelinks", 25)),
                               "country_filter": country_filter}
        report(0.02, f"Querying Wikidata for films {w0}-{w1}{' (' + country + ')' if country else ''} ...")
        r = http.get("https://query.wikidata.org/sparql", params={"query": query}, interval=1.0,
                     headers={"Accept": "application/sparql-results+json"})
        rows += r.json()["results"]["bindings"]
    with_plot = bool(cfg.get("include_wikipedia", True))
    for n, b in enumerate(rows):
        v = {k: x["value"] for k, x in b.items()}
        title = v.get("filmLabel", "")
        if not title or re.fullmatch(r"Q\d+", title):  # no en/mul label: use the Wikipedia article title
            from urllib.parse import unquote
            title = unquote(v.get("article", "").rsplit("/wiki/", 1)[-1]).replace("_", " ") or "Untitled film"
        report(n / max(1, len(rows)), f"Film: {title}")
        cast = ", ".join(v.get("cast", "").split(", ")[:12])
        facts = [f"{title} (film)", f"Release date: {v.get('released', '')[:10]}",
                 f"Director(s): {v.get('directors') or 'unknown'}", f"Genre(s): {v.get('genres') or 'unknown'}",
                 f"Main cast (partial): {cast or 'unknown'}"]
        if v.get("duration"):
            facts.append(f"Duration: {round(float(v['duration']))} minutes")
        if v.get("country"):
            facts.append(f"Country of origin: {v['country']}")
        qid = v["film"].rsplit("/", 1)[-1]
        yield FetchedDoc(external_id=f"wikidata:{qid}", title=f"{title} (Wikidata facts)", text="\n".join(facts),
                         url=v["film"], license="CC0 (Wikidata)", meta={"qid": qid})
        if with_plot and v.get("article"):
            wiki_title = v["article"].rsplit("/wiki/", 1)[-1].replace("_", " ")
            from urllib.parse import unquote
            yield from _wiki_pages(http, [unquote(wiki_title)])


# ---------------------------------------------------------------- History: Wikimedia "On this day"

def onthisday(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    days = int(cfg.get("days", 7))
    start = date.fromisoformat(cfg["start"]) if cfg.get("start") else date.today()
    for i in range(days):
        d = date.fromordinal(start.toordinal() + i)
        label = d.strftime("%B ") + str(d.day)
        report(i / max(1, days), f"On this day: {label}")
        data = http.get(f"https://api.wikimedia.org/feed/v1/wikipedia/en/onthisday/all/{d.month:02d}/{d.day:02d}").json()
        lines = [f"Historical events, births and deaths on {label} (any year)."]
        for kind, head in (("selected", "Selected events"), ("events", "Events"), ("births", "Births"), ("deaths", "Deaths")):
            items = sorted(data.get(kind, []), key=lambda e: e.get("year", 0))
            if kind in ("births", "deaths"):
                items = items[-40:]
            if items:
                lines.append(f"\n{head} on {label}:")
                lines += [f"- {e.get('year')}: {e.get('text')}" for e in items]
        yield FetchedDoc(external_id=f"otd:{d.month:02d}-{d.day:02d}", title=f"On this day: {label}", text="\n".join(lines),
                         url=f"https://en.wikipedia.org/wiki/{d.strftime('%B')}_{d.day}", license=WIKI_LICENSE)


# ---------------------------------------------------------------- Any website (polite crawler)

def _extract_html(raw: str, url: str) -> tuple[str, str]:
    import trafilatura
    from bs4 import BeautifulSoup
    text = trafilatura.extract(raw, url=url, include_comments=False, include_tables=True, favor_precision=True) or ""
    soup = BeautifulSoup(raw, "html.parser")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else url
    return title, text


def web(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    from bs4 import BeautifulSoup
    start = cfg["url"].strip()
    if urlparse(start).scheme not in ("http", "https"):
        raise ValueError("Only http(s) URLs can be crawled")
    max_pages, max_depth = int(cfg.get("max_pages", 20)), int(cfg.get("max_depth", 1))
    prefix = cfg.get("path_prefix") or ""
    include_pdfs = cfg.get("include_pdfs", True)  # linked PDFs on the same site count as pages
    ocr_mode = cfg.get("ocr") or "auto"
    host = urlparse(start).netloc
    seen, queue, done, skipped = {start}, [(start, 0)], 0, 0
    while queue and done < max_pages:
        url, depth = queue.pop(0)
        if not http.allowed(url):
            skipped += 1
            report(done / max_pages, f"robots.txt disallows {url} — skipped")
            continue
        report(done / max_pages, f"Crawling {url}")
        try:
            r = http.get(url, interval=max(1.0, http.crawl_delay(url) or 0))
        except Exception:
            continue
        ctype = r.headers.get("content-type", "")
        if "pdf" in ctype or urlparse(url).path.lower().endswith(".pdf"):
            if not include_pdfs or len(r.content) > 50_000_000:
                continue
            report(done / max_pages, f"Reading PDF {url}" + (" (OCR for scanned pages)" if ocr_mode != "off" else ""))
            from .ocr import pdf_pages
            pages, _ = pdf_pages(r.content, int(cfg.get("max_pdf_pages", 200)), ocr_mode)  # default engine (docTR)
            text = "\n\n".join(f"[page {i + 1}{', OCR' if o else ''}]\n{t.strip()}" for i, (t, o) in enumerate(pages))
            done += 1
            if len(re.sub(r"\[page \d+(, OCR)?\]", "", text).strip()) > 200:
                yield FetchedDoc(external_id=f"web:{url}", title=unquote(urlparse(url).path.rsplit("/", 1)[-1]) or url, text=text,
                                 url=url, license=cfg.get("license") or "Copyright of the website owner — stored locally for personal use",
                                 meta={"ocr_pages": sum(o for _, o in pages)})
            continue
        if "html" not in ctype:
            continue
        title, text = _extract_html(r.text, url)
        done += 1
        if len(text) > 200:
            yield FetchedDoc(external_id=f"web:{url}", title=title, text=text, url=url,
                             license=cfg.get("license") or "Copyright of the website owner — stored locally for personal use")
        if depth < max_depth:
            for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
                nxt = urldefrag(urljoin(url, a["href"]))[0]
                p = urlparse(nxt)
                if p.scheme in ("http", "https") and p.netloc == host and p.path.startswith(prefix) and nxt not in seen \
                        and not re.search(r"\.(jpg|jpeg|png|gif|zip|mp4|mp3|svg|css|js)$", p.path, re.I) \
                        and (include_pdfs or not p.path.lower().endswith(".pdf")):
                    seen.add(nxt)
                    queue.append((nxt, depth + 1))


# ---------------------------------------------------------------- Uploaded documents

def extract_file(path: Path, ocr: str = "auto", report: Callable[[int, int], None] | None = None) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf" or ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"):
        from .ocr import read_file
        pages = read_file(path.name, path.read_bytes(), ocr, report)
        return "\n\n".join(f"[page {i + 1}{', OCR' if was_ocr else ''}]\n{t.strip()}" for i, (t, was_ocr) in enumerate(pages))
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        return "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
    raw = path.read_text(encoding="utf-8", errors="replace")
    if ext in (".html", ".htm"):
        return _extract_html(raw, path.name)[1]
    return raw


def upload(cfg: dict, http: Http, report: Callable[[float, str], None]) -> Iterator[FetchedDoc]:
    path = Path(cfg["path"])
    ocr = cfg.get("ocr") or "auto"
    report(0.05, f"Extracting {path.name}")
    text = extract_file(path, ocr, lambda i, n: report(0.05 + 0.85 * i / max(1, n), f"Reading {path.name}: page {i + 1} of {n}"))
    if not re.sub(r"\[page \d+(, OCR)?\]", "", text).strip():
        raise RuntimeError(f"No text could be extracted from {path.name}" + (" (OCR is off for this upload)" if ocr == "off" else
                                                                             " (OCR found no readable text)"))
    n_ocr = text.count(", OCR]")
    yield FetchedDoc(external_id=f"file:{path.name}", title=cfg.get("title") or path.name, text=text, url=None,
                     license=cfg.get("license") or "Uploaded by user", meta={"file": path.name, "ocr_pages": n_ocr})


CONNECTORS: dict[str, Callable] = {
    "wikipedia": wikipedia, "oyez": oyez, "courtlistener": courtlistener, "indian_sc": indian_sc, "arxiv": arxiv,
    "wikidata_films": wikidata_films, "onthisday": onthisday, "web": web, "upload": upload,
}

DEFAULT_LICENSE = {
    "wikipedia": WIKI_LICENSE, "oyez": "CC BY-NC 4.0 (Oyez)", "courtlistener": "Public domain opinions (CourtListener)",
    "indian_sc": INSC_LICENSE,
    "arxiv": "arXiv metadata CC0", "wikidata_films": "CC0 (Wikidata) + CC BY-SA (Wikipedia)", "onthisday": WIKI_LICENSE,
    "web": "Website owner's terms", "upload": "Uploaded by user",
}
