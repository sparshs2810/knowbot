"""Unit tests for the pure logic (no Ollama or network needed). Run: .venv\\Scripts\\python -m pytest backend/tests -q"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import prompts  # noqa: E402
from app.dataset import supported  # noqa: E402
from app.rag import _add_missing_citations, _is_claim, _sentences  # noqa: E402
from app.vectorstore import chunk_text  # noqa: E402


def test_mode_detection():
    assert prompts.detect_mode("Who wrote Hamlet?") == "concise"
    assert prompts.detect_mode("Summarize the French Revolution") == "summary"
    assert prompts.detect_mode("Give me a TL;DR of Brown v. Board") == "summary"
    assert prompts.detect_mode("Explain in detail how vaccines work") == "detailed"
    assert prompts.detect_mode("Tell me everything about black holes") == "detailed"
    assert prompts.detect_mode("Explain in detail", "concise") == "concise"  # explicit choice wins
    assert prompts.detect_mode("tell me more") == "detailed"


def test_standalone_question_skips_without_history():
    from app.rag import standalone_question
    assert standalone_question("tell me more", [], "unused-model") == "tell me more"  # no history: no model call
    long_q = "What did the Supreme Court of India decide in Kesavananda Bharati about amending the Constitution"
    assert standalone_question(long_q, [{"role": "user", "content": "x"}], "unused-model") == long_q


def test_sentence_split_keeps_case_names_and_initials():
    s = _sentences("The vote in United States v. Rahimi was 8-1 [2]. Chief Justice John G. Roberts wrote it. The U.S. Supreme Court agreed [1].")
    assert s == ["The vote in United States v. Rahimi was 8-1 [2].", "Chief Justice John G. Roberts wrote it.", "The U.S. Supreme Court agreed [1]."]


def test_citation_fix_adds_and_corrects():
    text = "Nolan directed Oppenheimer [4]. It was released in 2023."
    s = _sentences(text)
    checks = [{"sentence": s[0], "supported": True, "cited_ok": False, "source": 2},
              {"sentence": s[1], "supported": True, "cited_ok": False, "source": 3}]
    # Same "sentence. [n]" convention as the training data.
    assert _add_missing_citations(text, checks, 5) == "Nolan directed Oppenheimer. [2] It was released in 2023. [3]"


def test_trailing_citation_stays_with_sentence():
    text = "- The term refers to rivalry between superpowers. [1]"
    assert _sentences(text) == ["- The term refers to rivalry between superpowers. [1]"]
    checks = [{"sentence": _sentences(text)[0], "supported": True, "cited_ok": True, "source": 1}]
    assert _add_missing_citations(text, checks, 3) == text  # no duplicate [1]


def test_drop_sentences_keeps_layout():
    from app.rag import _drop_sentences
    text = "### Ruling\nThe Court ruled 9-0 [1]. Warren wrote it alone forever [2].\n\n### Myths\n- Invented claim here [3].\n\n### Impact\n- It ended legal segregation in schools [1]."
    out = _drop_sentences(text, {"Warren wrote it alone forever [2].", "- Invented claim here [3]."})
    assert out == "### Ruling\nThe Court ruled 9-0 [1].\n\n### Impact\n- It ended legal segregation in schools [1]."


def test_refusal_is_not_a_claim():
    assert not _is_claim(prompts.REFUSAL)
    assert _is_claim("The Court ruled 8-1 in favor of the United States [2].")


def test_supported_requires_numbers_and_words():
    src = "Chief Justice John Roberts authored the 8-1 majority opinion of the Court in 2024."
    assert supported("Roberts authored the 8-1 majority opinion", src)
    assert not supported("Roberts authored the 7-2 majority opinion", src)  # wrong number
    assert not supported("Gorsuch dissented strongly against everyone", src)


def test_arxiv_parser_with_fake_feed():
    from app.connectors import arxiv
    feed = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.01234v2</id>
    <published>2024-01-03T18:00:00Z</published>
    <title>A Study of  Retrieval
      Augmented Generation</title>
    <summary>We study RAG.  It works.</summary>
    <author><name>Ada Lovelace</name></author><author><name>Alan Turing</name></author>
    <category term="cs.CL"/><category term="cs.AI"/>
  </entry>
</feed>"""

    class FakeResp:
        text = feed

    class FakeHttp:
        def get(self, url, params=None, headers=None, interval=None):
            assert "export.arxiv.org" in url and params["search_query"] == 'ti:"rag"'
            return FakeResp()

    docs = list(arxiv({"query": 'ti:"rag"', "limit": 5}, FakeHttp(), lambda p, m: None))
    assert len(docs) == 1
    d = docs[0]
    assert d.title == "A Study of Retrieval Augmented Generation"
    assert d.external_id == "arxiv:2401.01234" and d.url == "https://arxiv.org/abs/2401.01234v2"
    assert "Ada Lovelace, Alan Turing" in d.text and "We study RAG. It works." in d.text and "cs.CL, cs.AI" in d.text


def test_copy_rate_and_numbers():
    from app.dataset import copy_rate, numbers_ok
    src = "The Court held that the order was invalid because it violated Article 29 of the Constitution in 1951."
    assert copy_rate("The Court held that the order was invalid because it violated Article 29 [1].", src) > 0.8
    assert copy_rate("Judges struck the order down, finding it breached a constitutional guarantee in Article 29 [1].", src) < 0.2
    assert numbers_ok("This happened in 1951 [1].", src) and not numbers_ok("This happened in 1952 [1].", src)


def test_sources_from_prompt_and_cite():
    from app.dataset import _cite
    from app.training import _sources_from_prompt
    msg = prompts.user_message("Q?", [{"title": "A", "text": "alpha text"}, {"title": "B", "text": "beta\n\ntext"}], "concise")
    assert _sources_from_prompt(msg) == [{"title": "A", "text": "alpha text"}, {"title": "B", "text": "beta\n\ntext"}]
    checks = {"First point here.": {"supported": True, "source": 2}, "Second point there.": {"supported": True, "source": 1}}
    assert _cite("- First point here.\n- Second point there.", checks, [4, 2]) == "- First point here. [2]\n- Second point there. [4]"


def test_first_person_detection():
    from app.rag import FIRST_PERSON
    assert FIRST_PERSON.search("Our Gulbarg Society was burnt, including my grand mother [1].")
    assert FIRST_PERSON.search("I did not know Raiskhan before this time [1].")
    assert not FIRST_PERSON.search("The US Supreme Court and the U.S. Congress agreed [1].")
    assert not FIRST_PERSON.search("A witness stated that her grandmother was killed [1].")


def test_web_intent_tolerates_typos():
    from app.rag import _web_intent
    for yes in ["search the web", "serch it on teh web", "look it up onlin", "googel it", "check the internet for this",
                "can you seach online", "google it"]:
        assert _web_intent(yes), yes
    for no in ["who invented the web", "what is the internet", "tell me more", "who directed RRR", "check this claim"]:
        assert not _web_intent(no), no


def test_ocr_reads_a_scanned_page():
    """Draws text into an image, saves it as an image-only PDF, and checks OCR gets the words back (skips if OCR is missing)."""
    import pytest
    from app import ocr
    if not ocr.available():
        pytest.skip("rapidocr_onnxruntime / pypdfium2 not installed")
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (1700, 500), 255)
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default(size=48)
    d = ImageDraw.Draw(img)
    d.text((80, 100), "The Supreme Court allowed the appeal in 1962.", fill=0, font=font)
    d.text((80, 250), "Cess on sugar cane was held to be invalid.", fill=0, font=font)
    buf = BytesIO()
    img.save(buf, "PDF", resolution=200)
    off, _ = ocr.pdf_pages(buf.getvalue(), None, "off")
    pages, n = ocr.pdf_pages(buf.getvalue(), None, "auto")
    assert n == 1 and not off[0][0].strip()          # no text layer: a plain read finds nothing
    text, was_ocr = pages[0]
    assert was_ocr
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    assert {"supreme", "court", "appeal", "1962", "cess", "sugar", "invalid"} <= words, text


def test_chunking_overlap_and_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, size=600, overlap=100)
    assert len(chunks) > 3
    assert all(len(c) <= 700 for c in chunks)


def test_prompt_contains_sources_and_style():
    msgs = prompts.build_messages("Q?", [{"title": "T", "text": "body"}], "summary")
    assert msgs[0]["role"] == "system" and "[1] T\nbody" in msgs[-1]["content"]
    assert prompts.extract_question(msgs[-1]["content"]) == "Q?"
