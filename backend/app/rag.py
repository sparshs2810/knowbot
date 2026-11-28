"""Retrieval + grounded answer generation."""
from __future__ import annotations

import json
import re
from typing import Iterator

from . import db, ollama_client, prompts, vectorstore
from .config import DEFAULT_CHAT_MODEL, NUM_CTX

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does did what which who whom whose
when where why how this that these those it its as about into than then there their they them he she his her you your i me my we our
tell explain give list summarize summarise detail detailed please can could would should will shall may might much many more most""".split())

MIN_SIMILARITY = 0.45  # cosine similarity floor (nomic-embed-text); below this a chunk is treated as unrelated
K_BY_MODE = {"concise": 5, "summary": 8, "detailed": 10}


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1}


def retrieve(query: str, mode: str = "concise", source_ids: list[int] | None = None) -> list[dict]:
    """Vector search, then a light lexical re-rank (helps with names/case titles), then per-document diversity."""
    k = K_BY_MODE.get(mode, 5)
    if source_ids:
        return _retrieve_attachments(query, mode, source_ids)
    private = [r["id"] for r in db.q("SELECT id FROM sources WHERE category = 'attachment'")]
    hits = vectorstore.search(vectorstore.embed_query(query), k=max(30, k * 4), exclude_source_ids=private)
    qt = _terms(query)
    for h in hits:
        overlap = len(qt & _terms(h["title"] + " " + h["text"])) / max(1, len(qt))
        title_hit = len(qt & _terms(h["title"])) / max(1, len(qt))
        h["score"] = h["similarity"] + 0.15 * overlap + 0.10 * title_hit
    hits = [h for h in hits if h["similarity"] >= MIN_SIMILARITY]
    hits.sort(key=lambda h: h["score"], reverse=True)
    out, per_doc = [], {}
    top_doc = hits[0]["document_id"] if hits else None
    for h in hits:
        # The best-matching document may fill every slot (questions about one case/film need its later sections);
        # other documents are capped so one long article cannot crowd out the rest.
        cap = k if h["document_id"] == top_doc else (4 if mode == "detailed" else 3)
        if per_doc.get(h["document_id"], 0) >= cap:
            continue
        per_doc[h["document_id"]] = per_doc.get(h["document_id"], 0) + 1
        out.append(h)
        if len(out) >= k:
            break
    return out


def _retrieve_attachments(query: str, mode: str, source_ids: list[int]) -> list[dict]:
    """Chat attachments: a small file is used whole, in page order (so "what does this say?" and "summarize it" work);
    a big one by similarity, without the similarity floor (the user pointed at this file, so it is relevant)."""
    k = {"concise": 6, "summary": 10, "detailed": 12}.get(mode, 6)
    hits = vectorstore.search(vectorstore.embed_query(query), k=200, source_ids=source_ids)
    if len(hits) <= k:
        # chunk ids are "<document id>:<chunk number>": sort numerically to keep page order
        return sorted(hits, key=lambda h: (h["document_id"], int(str(h["id"]).rsplit(":", 1)[-1] or 0)))
    return sorted(hits, key=lambda h: h["similarity"], reverse=True)[:k]


def _citations(chunks: list[dict]) -> list[dict]:
    if not chunks:
        return []
    if chunks[0].get("web"):  # live web results: not in the database
        return [{"n": i + 1, "title": c["title"], "url": c["url"], "snippet": c["text"][:400], "similarity": round(c["similarity"], 3),
                 "document_id": None, "source": "Web search" if "wikipedia.org" not in c["url"] else "Wikipedia (live)",
                 "kind": "web", "license": "Read live for this answer; not stored"} for i, c in enumerate(chunks)]
    meta = {d["id"]: d for d in db.q(f"SELECT d.id, d.license, d.url, s.kind, s.name AS source_name FROM documents d "
                                      f"JOIN sources s ON s.id = d.source_id WHERE d.id IN ({','.join('?' * len(chunks))})",
                                      [c["document_id"] for c in chunks])}
    return [{"n": i + 1, "title": c["title"], "url": c.get("url") or meta.get(c["document_id"], {}).get("url"),
             "snippet": c["text"][:400], "similarity": round(c["similarity"], 3), "document_id": c["document_id"],
             "source": meta.get(c["document_id"], {}).get("source_name"), "kind": meta.get(c["document_id"], {}).get("kind"),
             "license": meta.get(c["document_id"], {}).get("license")} for i, c in enumerate(chunks)]


# Field order matters: the model first quotes its evidence and names what that evidence is about, then decides.
VERIFY_SCHEMA = {"type": "object", "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
    "i": {"type": "integer"}, "source": {"type": "integer"}, "evidence": {"type": "string"}, "evidence_event": {"type": "string"},
    "fact_moved": {"type": "boolean"}, "supported": {"type": "boolean"}, "cited_ok": {"type": "boolean"}},
    "required": ["i", "source", "evidence", "evidence_event", "fact_moved", "supported", "cited_ok"]}}},
    "required": ["results"]}

_ABBREV = {"v", "vs", "u.s", "mr", "mrs", "ms", "dr", "st", "no", "jr", "sr", "inc", "co", "corp", "ltd", "e.g", "i.e", "etc", "al",
           "gen", "gov", "sen", "rep", "fig", "approx", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}


def _split_line(line: str) -> list[str]:
    """Sentence split that does not break on 'v.', 'U.S.', initials ('John G. Roberts') or similar abbreviations."""
    out, start = [], 0
    for m in re.finditer(r"[.!?](?:\s*\[\d+\])*\s+(?=[A-Z\"(])", line):  # trailing [n] stays with its sentence
        before = line[start:m.start() + 1].rstrip(".!?")
        last = before.split()[-1].lower() if before.split() else ""
        if last.rstrip(".") in _ABBREV or re.fullmatch(r"[a-z]", last) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", last):
            continue
        out.append(line[start:m.end()].strip())
        start = m.end()
    out.append(line[start:].strip())
    return [s for s in out if s]


def _sentences(text: str) -> list[str]:
    return [s for line in text.split("\n") for s in _split_line(line)]


def _is_claim(s: str) -> bool:
    plain = re.sub(r"\[\d+\]|[#*_`>\-]", "", s).strip()
    return len(plain.split()) >= 5 and not plain.endswith(":") and not prompts.is_refusal(plain)


def verify(answer: str, chunks: list[dict], model: str, question: str | None = None) -> list[dict]:
    """Checks each factual sentence against the sources. Returns [{sentence, supported, source}] for claim sentences.
    `question` tells the verifier what "it"/"the incident" in the answer refers to."""
    sents = _sentences(answer)
    claims = [(i, s) for i, s in enumerate(sents) if _is_claim(s)]
    if not claims:
        return []
    def cites_of(s: str) -> str:
        ns = prompts.cited_numbers(s)
        return f" (cites {', '.join(f'[{n}]' for n in ns)})" if ns else " (no citation)"

    listing = "\n".join(f"{i}. {re.sub(r'\[\d+\]', '', s).strip()}{cites_of(s)}" for i, s in claims)
    asked = f"The statements answer this question: {question}\n\n" if question else ""
    prompt = (f"Sources:\n{prompts.format_sources(chunks)}\n\n{asked}Statements:\n{listing}\n\n"
              "For EACH statement fill in, in this order:\n"
              "- source: the number of the source that best supports it (check the one it cites first), or 0 if none does.\n"
              # The full quote matters: a key-words-only version (faster) stopped catching the riots-vs-train-fire mix-up.
              "- evidence: the shortest source sentence that backs it, copied, at most 40 words (\"\" if none).\n"
              "- evidence_event: which event or case the evidence sentence describes, in a few words.\n"
              "- fact_moved: true ONLY if the source says this fact about a different event, case or person than the one the "
              "statement attaches it to (e.g. the source says it about the riots that followed, the statement says it about "
              "the train fire; or the source says someone was acquitted, the statement says he led the attack). Different "
              "wording, a different grammatical subject, or a related part of the same story (the commission that "
              "investigated the incident, the government that appointed it) is NOT moved.\n"
              # Tuned on a small check set: rejects wrong judges/numbers, accepts paraphrases of OCR-noisy old judgments,
              # rejects facts moved from one event to another (riots vs. the train fire that preceded them).
              "- supported: true if every fact in it (names, numbers, dates, who did what, the outcome) is stated in or directly "
              "follows from the sources. Paraphrasing and summarising are fine, and OCR typos in the sources (e.g. \"G. 0.\" for "
              "\"G.O.\") are fine. False if it adds a fact the sources do not contain, contradicts them, attributes something "
              "to the wrong person, or attaches a fact to the wrong event, case or subject (for example the source says it about "
              "a later or related event, but the statement says it about the one being asked about). Words like \"it\" or "
              "\"the incident\" refer to the subject of the question.\n"
              "- cited_ok: does the source it cites actually contain that support? (false if it cites nothing or the wrong source)\n"
              "Return JSON: results = list of {i, source, evidence, evidence_event, fact_moved, supported, cited_ok}.")
    try:
        raw = ollama_client.chat(model, [{"role": "user", "content": prompt}],
                                 options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 400 + 300 * len(claims)},  # a cap only: too low cut the JSON off on long judgment / OCR quotes
                                 fmt=VERIFY_SCHEMA)
        res = {r["i"]: r for r in json.loads(raw).get("results", [])}
    except Exception:
        # Never block the answer, but never pass it as checked either (a cut-off JSON used to look like "all fine").
        return [{"index": i, "sentence": s, "supported": True, "cited_ok": True, "source": 0, "unverified": True} for i, s in claims]
    out = []
    for i, s in claims:
        r = res.get(i, {})
        supported, cited_ok, source = bool(r.get("supported", True)), bool(r.get("cited_ok", True)), int(r.get("source") or 0)
        if bool(r.get("fact_moved", False)):
            supported = False  # the fact exists, but about a different event/case/person
        elif not supported:
            # Deterministic backstop against an over-strict verifier: nearly all content words and every number of the
            # sentence appear in one cited source. (Invented names/numbers fail this check.)
            cited = [chunks[n - 1]["text"] for n in prompts.cited_numbers(s) if 1 <= n <= len(chunks)]
            if any(lexically_supported(s, t, 0.85) for t in cited):
                supported, cited_ok = True, True
        out.append({"index": i, "sentence": s, "supported": supported, "cited_ok": cited_ok, "source": source})
    return out


def lexically_supported(sentence: str, source: str, threshold: float) -> bool:
    from .dataset import supported as _sup
    return _sup(re.sub(r"\[\d+\]", "", sentence), source, threshold)


def _add_missing_citations(answer: str, checks: list[dict], n_sources: int) -> str:
    """For supported sentences that cite nothing or the wrong source, set the citation to the verified source."""
    fixes = {c["sentence"]: c["source"] for c in checks
             if c["supported"] and 1 <= c["source"] <= n_sources and (not c.get("cited_ok", True) or not re.search(r"\[\d+\]", c["sentence"]))}

    def fix(s: str) -> str:
        if s not in fixes:
            return s
        bare = re.sub(r"\s*\[\d+\]", "", s).rstrip()
        return f"{bare} [{fixes[s]}]"

    out = []
    for line in answer.split("\n"):
        indent = line[: len(line) - len(line.lstrip())]
        out.append(indent + " ".join(fix(s) for s in _split_line(line)) if line.strip() else line)
    return "\n".join(out)


def _drop_sentences(text: str, bad: set[str]) -> str:
    """Removes the given sentences but keeps headings, bullets and paragraph breaks. Headings left with no content go too."""
    lines = []
    for line in text.split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        indent = line[: len(line) - len(line.lstrip())]
        kept = [s for s in _split_line(line) if s not in bad]
        bullet = re.match(r"^\s*([-*•]|\d+[.)])\s*$", " ".join(kept) or "-")
        if kept and not bullet:
            lines.append(indent + " ".join(kept))
    # drop headings that are now followed only by another heading or the end
    out = []
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if not nxt or nxt.lstrip().startswith("#"):
                continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def verifier_model(chat_model: str) -> str:
    """A small model should not grade itself: verify with the chosen verifier, else the default 7B if installed."""
    chosen = db.get_setting("verifier_model")
    try:
        installed = {m["name"] for m in ollama_client.list_models()}
    except Exception:
        installed = set()
    for cand in (chosen, DEFAULT_CHAT_MODEL):
        if cand and (cand in installed or f"{cand}:latest" in installed):
            return cand
    return chat_model


# "I" only in capitals; "us" only lowercase (so "US"/"U.S." do not count); the rest in any case.
FIRST_PERSON = re.compile(r"\bI\b|\bus\b|\b(?i:my|our|we|me|mine|ours|myself)\b")
MAX_COPY = 0.25  # share of the answer's 5-word runs copied verbatim from the sources before it gets rephrased

REPHRASE_PROMPT = """Rewrite the answer below in your own words, like a teacher explaining it to a student.

Rules:
- Keep every fact exactly: names, numbers, dates, case titles, legal terms and who did what.
- Write in the third person. If the answer speaks as a witness or petitioner ("I", "my", "our"), say who said it instead
  (for example: "A witness, a resident of Gulbarg Society, stated that...", or "The petitioner said...").
- Do not add any fact, opinion or detail that is not in the answer.
- Change the wording and sentence structure; do not reuse long phrases from it. Short exact terms may stay, in quotation marks if they are quotes.
- Keep the same layout (paragraph, bullets or headings) and about the same length.
- Keep the [n] citation at the end of each sentence, pointing to the same source as before.
- Output only the rewritten answer.

Answer:
{answer}"""


def _first_person(text: str) -> list[str]:
    return sorted({w for w in FIRST_PERSON.findall(re.sub(r'"[^"]*"', "", text))})


def needs_rephrase(content: str, chunks: list[dict]) -> tuple[bool, float, bool]:
    """(needs it, share copied from the sources, speaks in the first person)."""
    from .dataset import copy_rate
    before = copy_rate(content, prompts.format_sources(chunks))
    first_person = bool(_first_person(content))
    return (before > MAX_COPY or first_person), before, first_person


def rephrase(content: str, chunks: list[dict], model: str, num_predict: int) -> tuple[str, float] | None:
    """Plain-words rewrite of a copied (or first-person) answer, WITHOUT checking it: the caller checks it once.
    Returns (rewrite, share copied) or None if no usable rewrite came back."""
    from .dataset import copy_rate
    sources_text = prompts.format_sources(chunks)
    _, before, first_person = needs_rephrase(content, chunks)
    prompt = REPHRASE_PROMPT.format(answer=content)
    for attempt in range(2):
        try:
            new = ollama_client.chat(model, [{"role": "user", "content": prompt}],
                                     options={"temperature": 0.3 if attempt == 0 else 0, "num_ctx": NUM_CTX,
                                              "num_predict": num_predict + 100}).strip()
        except Exception:
            return None
        if not new or prompts.is_refusal(new):
            continue
        left = _first_person(new)
        if left:
            # Second try names the exact words that must go.
            prompt = REPHRASE_PROMPT.format(answer=content) + (
                f"\n\nYour last rewrite still used the words {', '.join(left)}. Nobody in this answer is you: replace them "
                "with who it was (for example \"a witness\", \"her grandmother\", \"the residents' society\").")
            continue
        after = copy_rate(new, sources_text)
        if first_person or after < before:
            return new, after
    return None


def _all_ok(checks: list[dict]) -> bool:
    return bool(checks) and all(c["supported"] and not c.get("unverified") for c in checks)


CONDENSE_PROMPT = """Here is a conversation between a user and an assistant, followed by the user's new message.
Rewrite the new message as ONE standalone question that names its subject in full, so it can be understood without the
conversation (replace "it", "that", "he", "more" and similar with what they refer to). If it asks for more, ask for more
details about that subject. If the new message is already standalone or starts a new topic, return it unchanged.
Output only the question.

Conversation:
{conversation}

New message: {question}"""

_FOLLOWUP = re.compile(r"\b(it|its|that|this|these|those|they|them|their|he|him|his|she|her|more|else|after|before|then|"
                       r"same|above|previous|earlier|why|how come|continue|go on)\b", re.I)


UNDERSTAND_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}, "web_search": {"type": "boolean"},
                                                     "search_query": {"type": "string"}},
                     "required": ["question", "web_search", "search_query"]}

UNDERSTAND_PROMPT = """{conversation}The user's new message: {question}

Return JSON with:
- question: the message as ONE clear standalone question. Fix spelling mistakes and typos (also in names, places and titles
  when it is clear what was meant, e.g. "godhra kand" -> "Godhra kaand", "miranda vs arizonaa" -> "Miranda v. Arizona").
  If it is a follow-up ("tell me more", "what happened after that?", "search it on the web"), name the subject from the
  conversation. Remove any request to search the web from it. Keep the meaning and the language. Do not add words like
  "in detail" or "summarize" unless the user wrote them. Do not answer it.
- web_search: true only if the user asks to search or look it up on the web / internet / online / Google (typos count,
  e.g. "serch the web", "look it up onlin", "googel it", "check internet"). Otherwise false.
- search_query: 2-8 keywords a search engine would need for this question (names, event, year), e.g.
  "Godhra train burning 2002", "2024 Nobel Prize in Physics winners". No filler words."""

_INTENT_VERB = ("search", "serch", "seach", "look", "find", "check", "google", "browse", "lookup")
_INTENT_WEB = ("web", "internet", "online", "google", "net", "website", "websites")


def _web_intent(text: str) -> bool:
    """Typo-tolerant backup for "search the web" (used if the model call fails)."""
    import difflib
    words = re.findall(r"[a-z]+", text.lower())
    close = lambda w, vocab: bool(difflib.get_close_matches(w, vocab, n=1, cutoff=0.75))
    has_web = any(close(w, _INTENT_WEB) for w in words if len(w) >= 3)
    has_verb = any(close(w, _INTENT_VERB) for w in words if len(w) >= 4)
    return (has_web and has_verb) or any(close(w, ("google", "googled")) for w in words if len(w) >= 5)


def understand(question: str, history: list[dict], model: str, attached: list[str] | None = None) -> tuple[str, bool, str]:
    """(clean standalone question, user asked for a web search, keyword search query). One short model call.
    `attached`: names of files attached in this chat; "this", "it", "the image" refer to them."""
    lines = []
    for h in history[-6:]:
        text = re.sub(r"\s*\[\d+\]", "", h["content"])[:600]
        lines.append(f"{'User' if h['role'] == 'user' else 'Assistant'}: {text}")
    convo = ("Conversation so far:\n" + "\n".join(lines) + "\n\n") if lines else ""
    if attached:
        convo += (f"The user attached these files to the chat: {', '.join(attached)}. Words like \"this\", \"it\", "
                  "\"the file\", \"the image\", \"the page\" or \"the document\" refer to them; name the file in the question.\n\n")
    try:
        raw = ollama_client.chat(model, [{"role": "user", "content": UNDERSTAND_PROMPT.format(conversation=convo, question=question)}],
                                 options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 120}, fmt=UNDERSTAND_SCHEMA)
        d = json.loads(raw)
        q = str(d.get("question") or "").strip().strip('"')
        # The backup check only counts for short requests ("serch it onlin"); in a long question "web" may be the topic.
        web = bool(d.get("web_search")) or (len(question.split()) <= 8 and _web_intent(question))
        sq = str(d.get("search_query") or "").strip().strip('"')
        if q and len(q) <= 400:
            return q, web, (sq if 0 < len(sq) <= 150 else q)
    except Exception:
        pass
    q = standalone_question(question, history, model)
    return q, _web_intent(question), q


def standalone_question(question: str, history: list[dict], model: str) -> str:
    """Turns a follow-up ("tell me more", "what happened after that?") into a self-contained question using the chat
    history, so retrieval searches the right topic and the model knows what is being asked."""
    if not history or not (_FOLLOWUP.search(question) or len(question.split()) <= 6):
        return question  # long questions with no reference words are already standalone
    lines = []
    for h in history[-6:]:
        text = re.sub(r"\s*\[\d+\]", "", h["content"])[:600]
        lines.append(f"{'User' if h['role'] == 'user' else 'Assistant'}: {text}")
    convo = "\n".join(lines)
    try:
        out = ollama_client.chat(model, [{"role": "user", "content": CONDENSE_PROMPT.format(conversation=convo, question=question)}],
                                 options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 80}).strip()
    except Exception:
        out = ""
    out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
    if not out or len(out) > 300:
        # Fallback: glue on the last user question so retrieval at least has the topic.
        prev = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
        return f"{prev} {question}".strip()
    return out


def answer_stream(question: str, model: str, mode_requested: str = "auto", history: list[dict] | None = None,
                  allow_general: bool = False, source_ids: list[int] | None = None) -> Iterator[dict]:
    """Yields events: {"type": "meta"}, {"type": "token"}, {"type": "done"}."""
    history = history or []
    mode = prompts.detect_mode(question, mode_requested)
    asked = question
    # Every message: fix typos, resolve follow-ups, and spot "search the web" requests (one short call to the 7B).
    yield {"type": "status", "text": "Understanding the question..."}
    attached = [r["name"] for r in db.q(f"SELECT name FROM sources WHERE category = 'attachment' AND id IN "
                                        f"({','.join('?' * len(source_ids))})", source_ids)] if source_ids else []
    question, web, search_query = understand(question, history, verifier_model(model), attached)
    web_info = None
    if web:
        from . import websearch
        yield {"type": "status", "text": f"Searching the web ({websearch.provider()}) for: {search_query}"}
        try:
            chunks, web_info = websearch.retrieve(search_query, k=K_BY_MODE.get(mode, 5), rank_by=question)
        except Exception as e:
            chunks, web_info = [], {"error": f"{type(e).__name__}: {e}"[:200], "provider": websearch.provider()}
    else:
        chunks = retrieve(question, mode, source_ids)
    cites = _citations(chunks)
    def _same(a: str, b: str) -> bool:
        return re.sub(r"\W+", "", a.lower()) == re.sub(r"\W+", "", b.lower())
    yield {"type": "meta", "mode": mode, "citations": cites, "model": model, "web": web_info,
           **({"understood_as": question} if not _same(question, asked) else {})}

    if not chunks and not allow_general:
        # Nothing relevant retrieved: refuse deterministically instead of letting the model guess.
        yield {"type": "token", "text": prompts.REFUSAL}
        yield {"type": "done", "content": prompts.REFUSAL, "citations": [], "mode": mode,
               "flags": ["no_web_results" if web else "no_sources"]}
        return

    if not chunks and allow_general:
        msgs = [{"role": "system", "content": "Answer briefly from general knowledge. If unsure, say you are not sure. Do not invent specifics."},
                *history[-4:], {"role": "user", "content": question}]
        flags = ["general_knowledge_unverified"]
    else:
        msgs = prompts.build_messages(question, chunks, mode, history)
        flags = ["web_search"] if web else []

    num_predict = {"concise": 200, "summary": 450, "detailed": 1400}[mode]
    parts: list[str] = []
    for ev in ollama_client.chat_stream(model, msgs, options={"temperature": 0.1, "num_ctx": NUM_CTX, "num_predict": num_predict}):
        t = ev.get("message", {}).get("content", "")
        if t:
            parts.append(t)
            yield {"type": "token", "text": t}
    content = "".join(parts).strip()

    if chunks and content and not prompts.is_refusal(content):
        verifier = verifier_model(model)
        checks = None
        # Rewrite a copied / first-person draft BEFORE checking, so one fact-check covers the final text (it used to be
        # check -> rewrite -> check again: the check is the slowest step, 2-7 s each).
        need, before, _ = needs_rephrase(content, chunks)
        if need:
            yield {"type": "status", "text": f"Rephrasing in plain words ({verifier})..."}
            cand = rephrase(content, chunks, verifier, num_predict)
            if cand:
                yield {"type": "status", "text": f"Checking every claim against the sources ({verifier})..."}
                cand_checks = verify(cand[0], chunks, verifier, question)
                if _all_ok(cand_checks):
                    content, checks = cand[0], cand_checks
                    flags.append(f"rephrased:{round(before * 100)}:{round(cand[1] * 100)}")
                else:
                    flags.append("rephrase_rejected")  # fall back to checking the model's own draft
            else:
                flags.append("rephrase_rejected")
        if checks is None:
            yield {"type": "status", "text": f"Checking every claim against the sources ({verifier})..."}
            checks = verify(content, chunks, verifier, question)
        bad = [c for c in checks if not c["supported"]]
        if bad:
            yield {"type": "status", "text": f"Revising {len(bad)} unsupported claim(s)..."}
            fix_msgs = msgs + [{"role": "assistant", "content": content},
                               {"role": "user", "content": "These statements are NOT supported by the sources:\n" +
                                "\n".join(f"- {c['sentence']}" for c in bad) +
                                "\nRewrite your answer: correct or remove them using only the sources, keep the same answer style, "
                                "and cite every sentence with [n]. Output only the new answer."}]
            draft, draft_checks = content, checks
            content = ollama_client.chat(model, fix_msgs, options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": num_predict}).strip()
            flags.append("revised_after_verification")
            checks = verify(content, chunks, verifier, question)
            good_draft = [c for c in draft_checks if c["supported"]]
            if (prompts.is_refusal(content) or any(not c["supported"] for c in checks)) and good_draft:
                # The rewrite threw away verified facts or is still wrong: keep only the draft's verified sentences.
                content = _drop_sentences(draft, {c["sentence"] for c in draft_checks if not c["supported"]}) + \
                    "\n\n(Some details could not be verified in the sources and were left out.)"
                checks = good_draft
            if prompts.is_refusal(content) and verifier != model and chunks[0]["similarity"] >= 0.7:
                # The small model failed on clearly relevant sources: let the stronger verifier model answer once.
                yield {"type": "status", "text": f"Asking {verifier} to answer from the same sources..."}
                alt = ollama_client.chat(verifier, msgs, options={"temperature": 0.1, "num_ctx": NUM_CTX, "num_predict": num_predict}).strip()
                alt_checks = verify(alt, chunks, verifier, question)
                if alt and not prompts.is_refusal(alt) and alt_checks and all(c["supported"] for c in alt_checks):
                    content, checks = alt, alt_checks
                    flags.append(f"escalated_to:{verifier}")
            still = [c["sentence"] for c in checks if not c["supported"]]
            if still:
                flags.append("unsupported_claims")
                yield {"type": "unsupported", "sentences": still}
        if any(c.get("unverified") for c in checks):
            flags.append("not_verified")  # the fact-check itself failed: say so instead of passing the answer as checked
        content = _add_missing_citations(content, checks, len(cites))
        yield {"type": "replace", "content": content}

    used =[n for n in prompts.cited_numbers(content) if 1 <= n <= len(cites)]
    invalid = [n for n in prompts.cited_numbers(content) if n > len(cites)]
    if invalid:
        flags.append("invalid_citation_removed")
        content = re.sub(r"\[(\d{1,2})\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(cites) else "", content)
    if chunks and not used and not prompts.is_refusal(content):
        flags.append("uncited_answer")  # shown in the UI as a warning: the model answered without citing sources
    final_cites = [c for c in cites if c["n"] in used] if used else ([] if chunks else [])
    yield {"type": "done", "content": content, "citations": final_cites, "retrieved": cites, "flags": flags, "mode": mode}


# ---------------------------------------------------------------- chat persistence

def new_chat(title: str, model: str) -> int:
    return db.ex("INSERT INTO chats(title, model, created_at, updated_at) VALUES(?, ?, ?, ?)", (title[:80], model, db.now(), db.now()))


def history_for(chat_id: int) -> list[dict]:
    return db.q("SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))


def save_message(chat_id: int, role: str, content: str, mode: str | None = None, model: str | None = None,
                 citations: list | None = None, flags: list | None = None) -> int:
    db.ex("UPDATE chats SET updated_at = ? WHERE id = ?", (db.now(), chat_id))
    return db.ex("INSERT INTO messages(chat_id, role, content, mode, model, citations, flags, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                 (chat_id, role, content, mode, model, json.dumps(citations or []), json.dumps(flags or []), db.now()))
