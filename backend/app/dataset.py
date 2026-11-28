"""Turn stored knowledge into a quality-filtered chat fine-tuning dataset.

For each sampled chunk a local teacher model writes Q&A, a summary and a detailed explanation as JSON. Everything it
writes is checked against the chunk text; unsupported output is dropped. Examples are then wrapped in the SAME prompt
format used at chat time (prompts.build_messages) with the true chunk mixed among distractor chunks, so the student
learns to find the right source, cite it, keep the requested length, and refuse when the answer is not present.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import db, ollama_client, prompts
from .config import DATASET_DIR, NUM_CTX, TEACHER_MODEL
from .jobs import Job

TEACHER_SCHEMA = {
    "type": "object",
    "properties": {
        "qa": {"type": "array", "items": {"type": "object", "properties": {
            "question": {"type": "string"}, "answer": {"type": "string"}}, "required": ["question", "answer"]}},
        "summary_points": {"type": "array", "items": {"type": "string"}},
        "detailed_answer": {"type": "string"},
    },
    "required": ["qa", "summary_points", "detailed_answer"],
}

# The assistant must READ the sources and EXPLAIN them in its own words (not stitch copied sentences together),
# while staying strictly faithful. Faithfulness is checked by a verifier; copying is measured and rejected.
TEACHER_PROMPT = """You write model answers for a research assistant that reads sources and explains them in its own words.
Use ONLY the facts in the passage below — but do not copy its sentences. Understand it, then write clearly and naturally,
the way a knowledgeable person would explain it to a smart non-expert.

Title: {title}
Passage:
\"\"\"{text}\"\"\"

Return JSON with:
- "qa": {n_qa} question/answer pairs. Mix factual questions with "why"/"how"/"what was the effect" questions that require
  understanding, and where possible questions that combine two facts from the passage. Questions must be self-contained
  (name the subject, e.g. "In Miranda v. Arizona, ..."; never "the passage"/"the text"). Answers: 1-3 sentences in your own words.
- "summary_points": 3-5 bullet points (no bullet symbols) that capture the key ideas in your own words.
- "detailed_answer": a well-organised explanation (5-9 sentences, may use 2-3 short paragraphs) of what the passage
  says and why it matters, in your own words.

Rules: rephrase — never reuse more than 4 consecutive words from the passage, except names, titles, legal terms and
quotations that must be exact (put real quotations in quotation marks). Keep every name, number and date exactly as in the
passage. Do not add any fact, opinion or background that the passage does not state."""

META_REF = re.compile(r"\b(the|this) (passage|text|excerpt|paragraph)\b|\bthe (passage|text) (says|states|mentions|describes)", re.I)
BANNED_Q = re.compile(r"\b(the|this) (passage|text|article|excerpt|document|source|paragraph)\b|according to the", re.I)
WORD = re.compile(r"[a-z0-9]+")
STOP = set("the a an of in on at to for from by with and or is are was were be been it its as that this which who whom what "
           "when where how why their there they he she his her not no but than then also into over under after before".split())


def _content(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def supported(claim: str, source: str, threshold: float = 0.7) -> bool:
    """Most content words of the claim must appear in the source, and every number in the claim must appear in it."""
    src_words = set(_content(source))
    words = _content(claim)
    if not words:
        return False
    nums = re.findall(r"\d[\d,.]*", claim)
    src_norm = source.replace(",", "")
    if any(n.rstrip(".,").replace(",", "") not in src_norm for n in nums):
        return False
    return sum(w in src_words for w in words) / len(words) >= threshold


def _norm(s: str) -> str:
    return " ".join(WORD.findall(s.lower()))


def copy_rate(answer: str, sources: str, n: int = 5) -> float:
    """Share of the answer's word 5-grams that appear verbatim in the sources (0 = fully rephrased, 1 = copied)."""
    a = WORD.findall(re.sub(r"\[\d+\]", "", answer).lower())
    if len(a) < n:
        return 0.0
    src = WORD.findall(sources.lower())
    grams = {tuple(src[i:i + n]) for i in range(len(src) - n + 1)}
    ag = [tuple(a[i:i + n]) for i in range(len(a) - n + 1)]
    return sum(g in grams for g in ag) / len(ag)


def numbers_ok(text: str, source: str) -> bool:
    src = source.replace(",", "")
    return all(n.rstrip(".,").replace(",", "") in src for n in re.findall(r"\d[\d,.]*", re.sub(r"\[\d+\]", "", text)))


MAX_COPY = 0.35  # answers that reuse more than this share of 5-grams verbatim are rejected as too extractive


def _teacher(passage: list[dict], n_qa: int) -> dict:
    text = "\n\n".join(c["text"] for c in passage)
    raw = ollama_client.chat(TEACHER_MODEL, [{"role": "user", "content": TEACHER_PROMPT.format(title=passage[0]["title"], text=text, n_qa=n_qa)}],
                             options={"temperature": 0.5, "num_ctx": NUM_CTX, "num_predict": 1500}, fmt=TEACHER_SCHEMA)
    return json.loads(raw)


def _context(targets: list[dict], pool: list[dict], n_distractors: int, rng: random.Random) -> tuple[list[dict], list[int]]:
    """Gold chunk(s) mixed with distractors from other documents; returns the context and the gold source numbers."""
    others = [c for c in pool if c["document_id"] != targets[0]["document_id"]]
    ctx = rng.sample(others, min(n_distractors, len(others))) + list(targets)
    rng.shuffle(ctx)
    return ctx, [ctx.index(t) + 1 for t in targets]


def _cite(text: str, checks: dict[str, dict], gold: list[int]) -> str:
    """Rebuilds an answer with a citation after every sentence, pointing at the passage chunk the verifier matched."""
    from .rag import _split_line
    lines = []
    for line in text.split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        out = []
        for s in _split_line(line):
            bare = re.sub(r"\s*\[\d+\]", "", s).rstrip()
            c = checks.get(re.sub(r"^[-*•]\s*", "", bare))  # summary bullets were verified without their "- "
            src = c["source"] if c and 1 <= c["source"] <= len(gold) else 1
            out.append(f"{bare} [{gold[src - 1]}]")
        lines.append(" ".join(out))
    return "\n".join(lines)


def _example(question: str, ctx: list[dict], mode: str, answer: str, kind: str, doc_id: int) -> dict:
    msgs = prompts.build_messages(question, ctx, mode)
    msgs.append({"role": "assistant", "content": answer})
    return {"messages": msgs, "meta": {"kind": kind, "mode": mode, "document_id": doc_id}}


def generate(job: Job, max_chunks: int = 150, qa_per_chunk: int = 2, refusal_ratio: float = 0.15,
             val_ratio: float = 0.1, seed: int = 42, source_ids: list[int] | None = None, extend: str | None = None) -> dict:
    """extend: name of an earlier dataset whose train/val/eval examples are copied into the new one (add a topic without
    regenerating everything)."""
    base_dir = dataset_dir(extend) if extend else None
    if base_dir and not (base_dir / "train.jsonl").exists():
        raise ValueError(f"Dataset {extend} not found")
    rng = random.Random(seed)
    where = f"WHERE d.source_id IN ({','.join(str(int(s)) for s in source_ids)})" if source_ids else ""
    pool = db.q(f"SELECT c.id, c.document_id, c.text, d.title, d.source_id FROM chunks c JOIN documents d ON d.id = c.document_id {where}")
    pool = [c for c in pool if len(c["text"]) >= 300]
    if len(pool) < 10:
        raise RuntimeError("Need at least 10 stored chunks of 300+ characters. Add and sync knowledge sources first.")
    # Stratify: spread the sample across documents instead of taking many chunks from one long article.
    by_doc: dict[int, list[dict]] = {}
    for c in pool:
        by_doc.setdefault(c["document_id"], []).append(c)
    for v in by_doc.values():
        rng.shuffle(v)
    # Balance across sources first (one huge source, e.g. 40k judgments, must not crowd out the others), then across
    # documents within a source, then across chunks within a document.
    by_src: dict[int, list[int]] = {}
    for d, v in by_doc.items():
        by_src.setdefault(v[0]["source_id"], []).append(d)
    for ds in by_src.values():
        rng.shuffle(ds)
    src_iters = {s: [(d, 0) for d in ds] for s, ds in by_src.items()}
    sample: list[dict] = []
    while len(sample) < max_chunks and any(src_iters.values()):
        for s in list(src_iters):
            q = src_iters[s]
            if not q or len(sample) >= max_chunks:
                continue
            d, k = q.pop(0)
            sample.append(by_doc[d][k])
            if k + 1 < len(by_doc[d]):
                q.append((d, k + 1))  # this document's next chunk comes after the source's other documents

    docs = sorted(by_doc)
    rng.shuffle(docs)
    val_docs = set(docs[: max(1, int(len(docs) * val_ratio))])

    stats = Counter()
    examples: list[dict] = []
    seen_q: set[str] = set()
    from . import rag
    chunk_by_id = {c["id"]: c for c in pool}
    copy_rates: list[float] = []
    for i, chunk in enumerate(sample):
        job.progress(i / len(sample) * 0.95, f"Teacher ({TEACHER_MODEL}) on: {chunk['title'][:60]}")
        # 40% of passages span two consecutive chunks, so answers must combine information.
        doc_s, idx = chunk["id"].split(":")
        nxt = chunk_by_id.get(f"{doc_s}:{int(idx) + 1}")
        passage = [chunk, nxt] if nxt and rng.random() < 0.4 else [chunk]
        src = "\n\n".join(c["text"] for c in passage)
        try:
            out = _teacher(passage, qa_per_chunk)
        except Exception as e:
            stats["teacher_error"] += 1
            job.log(f"teacher error on {chunk['id']}: {e}")
            continue

        cands: list[tuple[str, str | None, str]] = []
        for qa in out.get("qa", [])[:qa_per_chunk]:
            q, a = qa.get("question", "").strip(), qa.get("answer", "").strip()
            if not q or not a or len(q) < 15 or len(a) < 5:
                stats["rejected_empty"] += 1; continue
            if BANNED_Q.search(q):
                stats["rejected_vague_question"] += 1; continue
            if len(a.split()) > 80:
                stats["rejected_too_long"] += 1; continue
            if _norm(q) in seen_q:
                stats["rejected_duplicate"] += 1; continue
            seen_q.add(_norm(q))
            cands.append(("qa", q, a))
        pts = [p.strip(" -*•").strip() for p in out.get("summary_points", []) if p.strip()]
        if len(pts) >= 3:
            cands.append(("summary", None, "\n".join(pts)))
        det = (out.get("detailed_answer") or "").strip()
        if len(det.split()) >= 50:
            cands.append(("detailed", None, det))

        # Cheap filters first: exact numbers, and not copied from the passage.
        keep = []
        for kind, q, t in cands:
            if not numbers_ok(t, src):
                stats["rejected_wrong_number"] += 1; continue
            cr = copy_rate(t, src)
            if cr > MAX_COPY:
                stats[f"rejected_too_extractive_{kind}"] += 1; continue
            keep.append((kind, q, t, cr))
        if not keep:
            continue

        # Faithfulness: one verifier call checks every sentence of every candidate against the passage.
        all_sents = [s for _, _, t, _ in keep for s in rag._sentences(t)]
        checks = {re.sub(r"\s*\[\d+\]", "", c["sentence"]).rstrip(): c
                  for c in rag.verify("\n".join(all_sents), [{"title": c["title"], "text": c["text"]} for c in passage], TEACHER_MODEL)}
        bad = {s for s, c in checks.items() if not c["supported"]}
        # Answers talk about the subject, never about "the passage"/"the text" the teacher was shown.
        bad |= {re.sub(r"\s*\[\d+\]", "", s).rstrip() for s in all_sents if META_REF.search(s)}

        for kind, q, t, cr in keep:
            sents = [re.sub(r"\s*\[\d+\]", "", s).rstrip() for s in rag._sentences(t)]
            n_bad = sum(s in bad for s in sents)
            if kind == "qa":
                if n_bad:
                    stats["rejected_unfaithful_qa"] += 1; continue
                ctx, gold = _context(passage, pool, rng.randint(2, 4), rng)
                examples.append({**_example(q, ctx, "concise", _cite(t, checks, gold), "qa", chunk["document_id"]),
                                 "reference": t, "gold_n": gold[0], "gold": gold})
                stats["qa"] += 1
                copy_rates.append(cr)
                # Refusal example: same question, but the true sources are removed from the context.
                if rng.random() < refusal_ratio * 2:
                    others = [c for c in pool if c["document_id"] != chunk["document_id"] and not supported(t, c["text"], 0.5)]
                    if len(others) >= 3:
                        neg = rng.sample(others, rng.randint(3, 4))
                        examples.append({**_example(q, neg, "concise", prompts.REFUSAL, "refusal", chunk["document_id"]), "reference": prompts.REFUSAL})
                        stats["refusal"] += 1
            elif kind == "summary":
                good = [s for s in sents if s not in bad]
                stats["summary_points_dropped"] += len(sents) - len(good)
                if len(good) < 3:
                    continue
                ctx, gold = _context(passage, pool, rng.randint(1, 3), rng)
                q = rng.choice(["Summarize what the sources say about {t}.", "Give me a summary of {t}.", "What are the key points about {t}?"]).format(t=chunk["title"])
                body = "\n".join(f"- {s}" for s in good[:5])
                examples.append({**_example(q, ctx, "summary", _cite(body, checks, gold), "summary", chunk["document_id"])})
                stats["summary"] += 1
                copy_rates.append(cr)
            else:
                kept = rag._drop_sentences(t, bad)
                stats["detailed_sentences_dropped"] += n_bad
                if len([s for s in rag._sentences(kept) if rag._is_claim(s)]) < 4:
                    continue
                ctx, gold = _context(passage, pool, rng.randint(1, 3), rng)
                q = rng.choice(["Explain {t} in detail.", "Give me a comprehensive explanation of {t}.", "Tell me everything the sources say about {t}."]).format(t=chunk["title"])
                examples.append({**_example(q, ctx, "detailed", _cite(kept, checks, gold), "detailed", chunk["document_id"])})
                stats["detailed"] += 1
                copy_rates.append(cr)
    if copy_rates:
        stats["avg_copy_rate_pct"] = round(100 * sum(copy_rates) / len(copy_rates))


    job.progress(0.97, "Writing dataset files")
    rng.shuffle(examples)
    train = [e for e in examples if e["meta"]["document_id"] not in val_docs]
    val = [e for e in examples if e["meta"]["document_id"] in val_docs]
    if len(val) < 5 and len(train) > 20:  # tiny corpora: fall back to a random split
        cut = max(5, int(len(examples) * val_ratio))
        val, train = examples[:cut], examples[cut:]
    name = datetime.now().strftime("ds-%Y%m%d-%H%M%S")
    out_dir = DATASET_DIR / name
    out_dir.mkdir(parents=True)
    for fname, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"], "meta": r["meta"]}, ensure_ascii=False) + "\n")
    # Held-out eval set (from val documents only): question + its sources + reference answer.
    with (out_dir / "eval.jsonl").open("w", encoding="utf-8") as f:
        for r in val:
            if r["meta"]["kind"] in ("qa", "refusal"):
                user = r["messages"][-2]["content"]
                f.write(json.dumps({"messages": r["messages"][:-1], "reference": r.get("reference"), "kind": r["meta"]["kind"],
                                    "gold_n": r.get("gold_n"), "gold": r.get("gold"), "question": prompts.extract_question(user)}, ensure_ascii=False) + "\n")
    new_counts = {"train": len(train), "val": len(val)}
    totals = dict(new_counts)
    if base_dir:
        base_info = json.loads((base_dir / "info.json").read_text(encoding="utf-8"))
        for fname in ("train.jsonl", "val.jsonl", "eval.jsonl"):
            old = (base_dir / fname).read_text(encoding="utf-8") if (base_dir / fname).exists() else ""
            with (out_dir / fname).open("a", encoding="utf-8") as f:
                f.write(old)
        totals = {"train": len(train) + base_info["train"], "val": len(val) + base_info["val"]}
        for k, v in base_info.get("stats", {}).items():
            stats[k] += v
    info = {"name": name, "created_at": db.now(), "teacher": TEACHER_MODEL, "chunks_sampled": len(sample), "documents": len(by_doc),
            "train": totals["train"], "val": totals["val"], "stats": dict(stats), "extended_from": extend, "new_examples": new_counts,
            "params": {"max_chunks": max_chunks, "qa_per_chunk": qa_per_chunk, "refusal_ratio": refusal_ratio, "seed": seed,
                       "source_ids": source_ids}}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def list_datasets() -> list[dict]:
    out = []
    for d in sorted(DATASET_DIR.iterdir(), reverse=True):
        if (d / "info.json").exists():
            out.append(json.loads((d / "info.json").read_text(encoding="utf-8")))
    return out


def samples(name: str, n: int = 8) -> list[dict]:
    path = dataset_dir(name) / "train.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()[:200]]
    random.Random(1).shuffle(rows)
    picked, kinds = [], Counter()
    for r in rows:  # show a mix of kinds
        if kinds[r["meta"]["kind"]] < max(2, n // 4):
            kinds[r["meta"]["kind"]] += 1
            picked.append({"kind": r["meta"]["kind"], "question": prompts.extract_question(r["messages"][-2]["content"]),
                           "answer": r["messages"][-1]["content"], "n_sources": r["messages"][-2]["content"].count("\n[")+1})
    return picked[:n]


def dataset_dir(name: str) -> Path:
    if not re.fullmatch(r"ds-\d{8}-\d{6}", name):
        raise ValueError("Bad dataset name")
    return DATASET_DIR / name
