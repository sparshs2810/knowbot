"""Source management and sync: fetch -> detect changes by content hash -> chunk -> embed -> store."""
from __future__ import annotations

import hashlib
import json

from . import db, vectorstore
from .connectors import CONNECTORS, DEFAULT_LICENSE, FetchedDoc, Http
from .jobs import Job

# One-click starter packs covering the requested domains. All are free, keyless sources.
PRESETS = [
    {"id": "scotus_landmark", "kind": "wikipedia", "category": "supreme_court", "name": "Landmark Supreme Court cases (Wikipedia)",
     "config": {"titles": ["Marbury v. Madison", "McCulloch v. Maryland", "Dred Scott v. Sandford", "Plessy v. Ferguson",
                           "Brown v. Board of Education", "Gideon v. Wainwright", "Miranda v. Arizona", "Loving v. Virginia",
                           "Roe v. Wade", "United States v. Nixon", "Citizens United v. FEC", "Obergefell v. Hodges",
                           "Dobbs v. Jackson Women's Health Organization", "New York Times Co. v. Sullivan", "Mapp v. Ohio"]}},
    {"id": "scotus_recent", "kind": "oyez", "category": "supreme_court", "name": "Recent Supreme Court terms (Oyez)",
     "config": {"terms": ["2022", "2023"], "limit_per_term": 20}},
    {"id": "india_sc_landmark", "kind": "wikipedia", "category": "supreme_court", "name": "Landmark Supreme Court of India cases (Wikipedia)",
     "config": {"titles": ["Kesavananda Bharati v. State of Kerala", "Maneka Gandhi v. Union of India", "Minerva Mills v. Union of India",
                           "Golaknath v. State of Punjab", "ADM Jabalpur v. Shivkant Shukla", "Indira Nehru Gandhi v. Raj Narain",
                           "S. R. Bommai v. Union of India", "Indra Sawhney v. Union of India", "Vishaka v. State of Rajasthan",
                           "Mohd. Ahmed Khan v. Shah Bano Begum", "Olga Tellis v. Bombay Municipal Corporation",
                           "K. S. Puttaswamy v. Union of India", "Navtej Singh Johar v. Union of India", "Shayara Bano v. Union of India",
                           "Joseph Shine v. Union of India", "Shreya Singhal v. Union of India", "National Legal Services Authority v. Union of India",
                           "M. C. Mehta v. Union of India", "A. K. Gopalan v. State of Madras", "Indian Young Lawyers Association v. State of Kerala",
                           "2019 Supreme Court verdict on Ayodhya dispute", "Supreme Court of India", "Basic structure doctrine"]}},
    {"id": "india_sc_all", "kind": "indian_sc", "category": "supreme_court",
     "name": "All Supreme Court of India judgments, 1950-present (full text, ~43,600; takes hours)",
     "config": {"years": "all", "limit_per_year": 0, "max_pages": 60, "bulk": True, "skip_existing": True}},
    {"id": "films_recent", "kind": "wikidata_films", "category": "movies", "name": "Notable recent films (Wikidata + Wikipedia)",
     "config": {"year_from": 2022, "year_to": 2024, "limit": 25, "min_sitelinks": 40, "include_wikipedia": True}},
    {"id": "india_films", "kind": "wikidata_films", "category": "movies", "name": "Indian films, 1940-today (Wikidata + Wikipedia)",
     "config": {"year_from": 1940, "year_to": 2026, "limit": 50, "per_decade": True, "min_sitelinks": 5, "country_qid": "Q668",
                "exclude_country_qids": ["Q30"],
                "include_wikipedia": True}},
    {"id": "science_core", "kind": "wikipedia", "category": "science", "name": "Core science topics (Wikipedia)",
     "config": {"titles": ["Photosynthesis", "General relativity", "Quantum mechanics", "DNA", "Evolution", "Plate tectonics",
                           "Periodic table", "Black hole", "CRISPR gene editing", "Climate change", "Vaccine", "Big Bang"]}},
    # Category + date-sorted arXiv queries are throttled (429); a title query is cheap for their API.
    {"id": "arxiv_ai", "kind": "arxiv", "category": "science", "name": "AI research papers (arXiv)",
     "config": {"query": 'ti:"large language model"', "limit": 15, "sort": "relevance"}},
    {"id": "history_core", "kind": "wikipedia", "category": "history", "name": "World history (Wikipedia)",
     "config": {"titles": ["World War I", "World War II", "French Revolution", "American Revolution", "Roman Empire",
                           "Industrial Revolution", "Cold War", "Renaissance", "Fall of the Berlin Wall", "Apollo 11"]}},
    {"id": "history_otd", "kind": "onthisday", "category": "history", "name": "On this day (next 7 days)", "config": {"days": 7}},
    {"id": "tech_core", "kind": "wikipedia", "category": "technology", "name": "Technology (Wikipedia)",
     "config": {"titles": ["Transistor", "Internet", "World Wide Web", "Linux", "Large language model", "Transformer (deep learning architecture)",
                           "GPU", "Blockchain", "Smartphone", "Cloud computing", "Python (programming language)"]}},
    {"id": "general_core", "kind": "wikipedia", "category": "general", "name": "General knowledge (Wikipedia)",
     "config": {"titles": ["Earth", "Moon", "Human body", "United Nations", "Olympic Games", "Mount Everest", "Amazon rainforest", "Solar System"]}},
]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def create_source(kind: str, name: str, category: str, config: dict, license: str | None = None) -> int:
    if kind not in CONNECTORS:
        raise ValueError(f"Unknown source kind '{kind}'. Valid: {', '.join(CONNECTORS)}")
    return db.ex("INSERT INTO sources(kind, name, category, config, license, status, created_at) VALUES(?, ?, ?, ?, ?, 'new', ?)",
                 (kind, name, category, json.dumps(config), license or DEFAULT_LICENSE.get(kind), db.now()))


def list_sources() -> list[dict]:
    rows = db.q("""SELECT s.*, COUNT(d.id) AS doc_count,
                     (SELECT COUNT(*) FROM chunks c JOIN documents d2 ON d2.id = c.document_id WHERE d2.source_id = s.id) AS chunk_count
                   FROM sources s LEFT JOIN documents d ON d.source_id = s.id GROUP BY s.id ORDER BY s.id DESC""")
    for r in rows:
        r["config"] = json.loads(r["config"])
        r["last_result"] = json.loads(r["last_result"]) if r.get("last_result") else None
    return rows


def delete_source(source_id: int) -> None:
    vectorstore.delete_source(source_id)
    db.ex("DELETE FROM sources WHERE id = ?", (source_id,))


class _Writer:
    """Buffers changed documents and writes them in batches: one large embedding call stream and one vector-table
    append per batch (thousands of tiny appends would fragment LanceDB and make search slow).

    Documents are first written with content_hash 'pending:<hash>' and marked final only after their vectors are stored,
    so a crash mid-batch is repaired on the next sync instead of leaving documents without vectors."""

    def __init__(self, source_id: int, job: Job, max_chunks: int = 4000):
        from concurrent.futures import ThreadPoolExecutor
        self.source_id, self.job, self.max_chunks = source_id, job, max_chunks
        self.pending: list[tuple[FetchedDoc, str, str, list[str], int | None]] = []
        self.n_chunks = 0
        # One batch is embedded/written in the background while the next is being fetched (GPU and CPU both stay busy).
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kb-writer")
        self._inflight = None

    def add(self, doc: FetchedDoc) -> str:
        text = doc.text.strip()
        if len(text) < 50:
            return "empty"
        if any(p[0].external_id == doc.external_id for p in self.pending):
            return "unchanged"  # duplicate within this batch
        h = _hash(text)
        existing = db.one("SELECT id, content_hash FROM documents WHERE source_id = ? AND external_id = ?", (self.source_id, doc.external_id))
        if existing and existing["content_hash"] == h:
            db.ex("UPDATE documents SET fetched_at = ? WHERE id = ?", (db.now(), existing["id"]))
            return "unchanged"
        chunks = vectorstore.chunk_text(text)
        self.pending.append((doc, text, h, chunks, existing["id"] if existing else None))
        self.n_chunks += len(chunks)
        if self.n_chunks >= self.max_chunks:
            self.flush()
        return "updated" if existing else "added"

    def flush(self) -> None:
        """Hands the current batch to the background writer (waits for the previous batch first, so memory stays bounded)."""
        self.wait()
        if not self.pending:
            return
        pending, self.pending, self.n_chunks = self.pending, [], 0  # always cleared, even on failure
        self._inflight = self._pool.submit(self._write_batch, pending)

    def wait(self) -> None:
        if self._inflight is not None:
            fut, self._inflight = self._inflight, None
            try:
                fut.result()
            except Exception as e:  # a failed batch is logged; its documents stay 'pending' and are redone next sync
                self.job.log(f"Batch write failed: {e}")

    def close(self) -> None:
        self.flush()
        self.wait()
        self._pool.shutdown(wait=True)

    def _write_batch(self, pending: list) -> None:
        written: list[tuple[int, str]] = []
        texts = [f"{doc.title}\n{c}" for doc, _, _, chunks, _ in pending for c in chunks]  # title helps short chunks
        self.job.log(f"Embedding {len(texts)} chunks from {len(pending)} documents")
        vectors = vectorstore.embed_docs(texts)
        rows, k = [], 0
        for doc, text, h, chunks, doc_id in pending:
            start = k
            k += len(chunks)
            try:
                doc_id = self._write_doc(doc, text, h, chunks, doc_id)
            except Exception as e:
                self.job.log(f"Failed to store {doc.title}: {e}")
                continue
            rows += [{"id": f"{doc_id}:{i}", "document_id": doc_id, "source_id": self.source_id, "title": doc.title,
                      "url": doc.url or "", "text": c, "vector": vectors[start + i]} for i, c in enumerate(chunks)]
            written.append((doc_id, h))
        vectorstore.add(rows)
        db.many("UPDATE documents SET content_hash = ? WHERE id = ?", [(h, i) for i, h in written])

    def _write_doc(self, doc: FetchedDoc, text: str, h: str, chunks: list[str], doc_id: int | None) -> int:
        """Writes the document and its chunks to SQLite, marked pending until its vectors are stored."""
        if doc_id is None:  # a crashed earlier batch may have left this document behind
            row = db.one("SELECT id FROM documents WHERE source_id = ? AND external_id = ?", (self.source_id, doc.external_id))
            doc_id = row["id"] if row else None
        if doc_id:
            vectorstore.delete_document(doc_id)
            db.ex("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            db.ex("UPDATE documents SET title = ?, url = ?, license = ?, content_hash = ?, text = ?, meta = ?, fetched_at = ?, updated_at = ? WHERE id = ?",
                  (doc.title, doc.url, doc.license, f"pending:{h}", text, json.dumps(doc.meta), db.now(), db.now(), doc_id))
        else:
            doc_id = db.ex("INSERT INTO documents(source_id, external_id, title, url, license, content_hash, text, meta, fetched_at, updated_at) "
                           "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (self.source_id, doc.external_id, doc.title, doc.url, doc.license, f"pending:{h}", text, json.dumps(doc.meta), db.now(), db.now()))
        db.many("INSERT INTO chunks(id, document_id, idx, text) VALUES(?, ?, ?, ?)", [(f"{doc_id}:{i}", doc_id, i, c) for i, c in enumerate(chunks)])
        return doc_id


def sync_source(source_id: int, job: Job) -> dict:
    src = db.one("SELECT * FROM sources WHERE id = ?", (source_id,))
    if not src:
        raise ValueError("Source not found")
    db.ex("UPDATE sources SET status = 'syncing' WHERE id = ?", (source_id,))
    counts = {"added": 0, "updated": 0, "unchanged": 0, "empty": 0, "errors": 0}
    cfg = json.loads(src["config"])
    if cfg.get("skip_existing"):  # bulk sources: don't re-download what is already stored (makes big syncs resumable)
        done = db.q("SELECT external_id FROM documents WHERE source_id = ? AND content_hash NOT LIKE 'pending:%'", (source_id,))
        cfg["skip_ids"] = [d["external_id"] for d in done]
        counts["skipped_existing"] = len(done)
    writer = _Writer(source_id, job)
    http = Http()
    status = "error"
    try:
        for doc in CONNECTORS[src["kind"]](cfg, http, lambda p, m: job.progress(p * 0.98, m)):
            job.check()
            try:
                counts[writer.add(doc)] += 1
            except Exception as e:  # one bad document should not stop the sync
                counts["errors"] += 1
                job.log(f"Failed to store {doc.title}: {e}")
        writer.close()
        if vectorstore.count() >= vectorstore.INDEX_MIN_ROWS:
            job.progress(0.99, "Building/refreshing the vector search index")
            vectorstore.optimize()
        status = "ok"
        return counts
    finally:
        try:
            writer.close()  # keep what was fetched before a cancel/error (no-op if already closed)
        except Exception as e:
            job.log(f"Final flush failed: {e}")
        db.ex("UPDATE sources SET status = ?, last_synced_at = ?, last_result = ? WHERE id = ?",
              (status, db.now(), json.dumps(counts), source_id))


def rebuild_index(job: Job) -> dict:
    """Re-embed every stored chunk (needed after changing the embedding model)."""
    vectorstore.drop_all()
    docs = db.q("SELECT id, source_id, title, url FROM documents")
    for n, d in enumerate(docs):
        job.progress(n / max(1, len(docs)), f"Embedding {d['title']}")
        chunks = db.q("SELECT id, text FROM chunks WHERE document_id = ? ORDER BY idx", (d["id"],))
        vecs = vectorstore.embed_docs([f"{d['title']}\n{c['text']}" for c in chunks])
        vectorstore.add([{"id": c["id"], "document_id": d["id"], "source_id": d["source_id"], "title": d["title"],
                          "url": d["url"] or "", "text": c["text"], "vector": v} for c, v in zip(chunks, vecs)])
    return {"documents": len(docs), "vectors": vectorstore.count()}


def stats() -> dict:
    by_cat = db.q("""SELECT s.category, COUNT(DISTINCT d.id) AS documents FROM sources s LEFT JOIN documents d ON d.source_id = s.id
                     GROUP BY s.category""")
    return {"documents": db.one("SELECT COUNT(*) AS n FROM documents")["n"], "chunks": db.one("SELECT COUNT(*) AS n FROM chunks")["n"],
            "vectors": vectorstore.count(), "by_category": by_cat}
