"""Chunking, embeddings (Ollama) and the LanceDB vector table."""
from __future__ import annotations

import re
import threading

import lancedb
import pyarrow as pa

from . import ollama_client
from .config import EMBED_MODEL, VECTOR_DIR

TABLE = "chunks"
_lock = threading.RLock()
_db = None
_dim: int | None = None

# nomic-embed-text expects task prefixes; other models ignore them harmlessly.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Paragraph-aware chunks of roughly `size` characters with `overlap` characters carried over."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(text) <= size:
        return [text] if text else []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # very long paragraph: split on sentence boundaries
            cut = p.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            piece, p = p[:cut].strip(), p[cut:].strip()
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(piece)
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if cur else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = f"{tail}\n\n{p}" if tail else p
    if cur:
        chunks.append(cur)
    return chunks


def embed_docs(texts: list[str], batch: int = 128) -> list[list[float]]:  # 128 measured ~2x faster than 32 on an RTX 5060
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        out.extend(ollama_client.embed(EMBED_MODEL, [DOC_PREFIX + t for t in texts[i:i + batch]]))
    return out


INDEX_MIN_ROWS = 100_000  # below this a flat scan is fast enough and exact


def optimize() -> None:
    """Compacts small fragments and (re)builds an IVF-PQ ANN index so search stays fast with millions of chunks."""
    import math
    with _lock:
        t = _table()
        if t is None:
            return
        t.optimize()
        n = t.count_rows()
        if n < INDEX_MIN_ROWS:
            return
        if not _has_index(t):
            t.create_index(metric="cosine", vector_column_name="vector", num_partitions=max(64, int(math.sqrt(n))),
                           num_sub_vectors=max(1, (_dim or 768) // 16), replace=True)
        else:
            t.optimize()  # folds new rows into the existing index


def _has_index(t) -> bool:
    try:
        return bool(t.list_indices())
    except Exception:
        return False


def embed_query(text: str) -> list[float]:
    return ollama_client.embed(EMBED_MODEL, [QUERY_PREFIX + text])[0]


def _table(dim: int | None = None):
    global _db, _dim
    with _lock:
        if _db is None:
            _db = lancedb.connect(str(VECTOR_DIR))
        if TABLE in _db.table_names():
            t = _db.open_table(TABLE)
            _dim = t.schema.field("vector").type.list_size
            return t
        if dim is None:
            return None
        schema = pa.schema([
            pa.field("id", pa.string()), pa.field("document_id", pa.int64()), pa.field("source_id", pa.int64()),
            pa.field("title", pa.string()), pa.field("url", pa.string()), pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ])
        _dim = dim
        return _db.create_table(TABLE, schema=schema)


def add(rows: list[dict]) -> None:
    """rows: id, document_id, source_id, title, url, text, vector"""
    if not rows:
        return
    with _lock:
        t = _table(len(rows[0]["vector"]))
        if _dim != len(rows[0]["vector"]):
            raise RuntimeError(f"Embedding size {len(rows[0]['vector'])} does not match the index ({_dim}). "
                               "Changing the embedding model requires 'Rebuild index' on the Knowledge page.")
        t.add(rows)


def delete_document(document_id: int) -> None:
    with _lock:
        t = _table()
        if t is not None:
            t.delete(f"document_id = {int(document_id)}")


def delete_source(source_id: int) -> None:
    with _lock:
        t = _table()
        if t is not None:
            t.delete(f"source_id = {int(source_id)}")


def drop_all() -> None:
    global _dim
    with _lock:
        t = _table()
        if t is not None:
            _db.drop_table(TABLE)
            _dim = None


def count() -> int:
    t = _table()
    return t.count_rows() if t is not None else 0


def search(vector: list[float], k: int = 20, source_ids: list[int] | None = None,
           exclude_source_ids: list[int] | None = None) -> list[dict]:
    t = _table()
    if t is None:
        return []
    s = t.search(vector).metric("cosine").limit(k)
    if source_ids:
        # A few sources (e.g. a chat attachment): exact search over just their rows. The approximate index only probes
        # some partitions, so with a narrow filter it can miss most of a small file's passages.
        s = s.where(f"source_id IN ({','.join(str(int(i)) for i in source_ids)})", prefilter=True).bypass_vector_index()
    elif _has_index(t):  # ANN: probe more partitions and re-rank candidates with exact distances
        s = s.nprobes(40).refine_factor(10)
    if not source_ids and exclude_source_ids:  # chat attachments stay private to their chat
        s = s.where(f"source_id NOT IN ({','.join(str(int(i)) for i in exclude_source_ids)})", prefilter=True)
    rows = s.select(["id", "document_id", "source_id", "title", "url", "text"]).to_list()
    for r in rows:
        r["similarity"] = 1.0 - float(r.pop("_distance"))
    return rows
