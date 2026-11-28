# KnowBot — local RAG chatbot with QLoRA fine-tuning

Runs entirely on your machine: **Ollama** for inference and embeddings, **LanceDB** as the vector database,
**FastAPI** backend, **React** UI, and a real **QLoRA** pipeline (Hugging Face Transformers + PEFT + bitsandbytes)
whose output is converted to GGUF and registered back into Ollama. No paid APIs, no API keys required.

```
                ┌───────────── Knowledge ─────────────┐
 Wikipedia ─┐   │ fetch → hash check → chunk (1.2k)   │
 Oyez ──────┤   │ → embed (nomic-embed-text, Ollama)  │──► SQLite (docs, chunks, URL, license)
 Wikidata ──┤──►│ → upsert only changed documents     │──► LanceDB (vectors)
 arXiv ─────┤   └─────────────────────────────────────┘
 On-this-day│
 Any website│ (robots.txt respected)      question ─► retrieve (vector + keyword re-rank, similarity floor)
 PDF/DOCX ──┘                                     │       nothing relevant? ─► "I don't have information…"
                                                  ▼
                              chat model (Ollama; base or fine-tuned) writes a cited answer
                                                  ▼
                              verifier: every sentence checked against its cited source;
                              wrong citations corrected, unsupported claims → one rewrite → still bad = flagged
                                                  ▼
                                       answer + numbered sources (URL, license)
 Training:  chunks ─► teacher model writes Q&A / summaries / detailed answers ─► grounding filters
            ─► chat-format dataset (same prompt as live chat, with distractor sources + refusal cases)
            ─► QLoRA (4-bit NF4 + LoRA) ─► eval on held-out docs ─► merge ─► GGUF ─► `ollama create`
```

## Setup (Windows, PowerShell)

Needs Python 3.12, Node 20+, Ollama, and (for training) an NVIDIA GPU with ≥ 6 GB VRAM.

```powershell
cd knowbot
```
```powershell
python -m venv .venv
```
```powershell
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```
```powershell
.\.venv\Scripts\python -m pip install transformers peft bitsandbytes accelerate datasets pyyaml safetensors sentencepiece fastapi "uvicorn[standard]" httpx lancedb pyarrow trafilatura beautifulsoup4 pypdf python-docx python-multipart psutil numpy defusedxml pytest rapidocr_onnxruntime pypdfium2 python-doctr
```
`python-doctr` can pull in a CPU-only torch. If `python -c "import torch; print(torch.cuda.is_available())"` prints
`False` afterwards, re-run the CUDA torch install above (add `torchvision` to it).
GGUF export uses llama.cpp's Python converter (nothing is compiled). Install only `gguf-py`. Don't install llama.cpp's
requirements file: it pins a CPU-only torch that would replace the CUDA build.
```powershell
git clone --depth 1 https://github.com/ggml-org/llama.cpp training\tools\llama.cpp
```
```powershell
.\.venv\Scripts\python -m pip install .\training\tools\llama.cpp\gguf-py
```
Then start everything (pulls `nomic-embed-text` and `qwen2.5:7b` if missing, builds the UI once):
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```
Open http://127.0.0.1:8000. For UI development run the API on :8000 and `npm --prefix web run dev` (http://localhost:5173).

Optional settings: copy `.env.example` to `.env`. Recommended: set `KB_USER_AGENT` with your own contact (Wikimedia policy).

## Using it
1. **Models**: shows detected GPU/CPU/RAM, which Ollama models fit, one-click download, default model.
2. **Knowledge**: add starter packs (one per topic) or any source; upload PDF/DOCX/TXT/MD/HTML; **Refresh** re-fetches
   and re-embeds only documents whose content changed. "Test retrieval" shows what the bot would read.
3. **Chat**: concise by default. Say "summarize…" or "explain in detail…", or pick a style. Click a [n] to see
   the source passage, its URL and license. History is saved.
4. **Training**: generate dataset (optionally only from some sources, and/or added to an earlier dataset so a new topic
   doesn't require regenerating everything) → start QLoRA → watch loss → export to Ollama → evaluate base vs fine-tuned →
   "Use as default chat model". Runs checkpoint every 25 steps; a stopped run can resume. The adapter is downloadable.

## Knowledge sources (all free; tested 2026-11-24)
| Topic | Source | Key | License / terms |
|---|---|---|---|
| Supreme Court | Oyez API (facts, question, conclusion, votes) | none | CC BY-NC 4.0, non-commercial |
| Supreme Court | CourtListener v4 (full opinions) | free token (`COURTLISTENER_TOKEN`) | public-domain opinions |
| Supreme Court of India | "Indian Supreme Court Judgments" on AWS Open Data (metadata + full English judgment PDFs, 1950–present) | none | CC-BY-4.0 (Dattam Labs) |
| Supreme Court of India | Wikipedia landmark cases (Kesavananda Bharati, Puttaswamy, …) | none | CC BY-SA |
| Movies | Wikidata SPARQL (director, cast, genre, date) + Wikipedia article | none | CC0 / CC BY-SA |
| Science, technology | Wikipedia; arXiv API (abstracts) | none | CC BY-SA; arXiv metadata CC0 |
| History | Wikipedia; Wikimedia "On this day" feed | none | CC BY-SA |
| General | Wikipedia (titles, search or category) | none | CC BY-SA |
| Anything | Website crawler: same site, robots.txt + crawl-delay, ≥ 1 s per page | — | site owner's terms |

Every document stores its URL, license and content hash. Answers cite them.

## Answer rules (how "no fabrication" is enforced)
- Retrieval has a similarity floor. If nothing passes, the bot replies "I don't have information about that in my
  knowledge base." **without calling the model** (unless you tick "allow unverified general knowledge", which is labelled).
- The model is instructed to cite every sentence. A second pass checks each sentence against the sources it cites.
  Correct-but-miscited sentences get the right citation. Unsupported sentences trigger one rewrite. Anything still
  unsupported is shown to you as a warning.
- Answer styles: concise (1–3 sentences), summary (bullets), comprehensive (sectioned, cited).

## Web search, typos and follow-ups

Every message first goes through a short cleanup step (the verifier model, about half a second): typos are fixed
("who directd pather panchli?" → "Who directed Pather Panchali?"), follow-ups are turned into full questions ("tell me
more", "who was blamed for it?"), and requests to search the web are spotted, typos included ("serch the web",
"googel it", "look it up onlin").

When you ask for a web search, KnowBot searches, reads the top pages in parallel (robots.txt respected, short
timeouts), answers only from the most relevant passages with links as citations, and runs the same fact-check.
Pages are read for that answer only and are **not** saved to your knowledge base.

- Without a key it searches **Wikipedia live** (its API allows automated use).
- For whole-web search, create a free **Brave Search API** key and set `KB_BRAVE_API_KEY` in `.env`.
- Search-engine result pages (DuckDuckGo, Google, Bing) are not scraped: they block bots or forbid it.

## Images, scanned PDFs and chat attachments (OCR)

**In chat**, click 📎 (or drop a file on the message box) to attach images (PNG, JPG, TIFF, BMP, WEBP) or PDFs. The file
is read on this PC, with OCR for photos and scanned pages, and that chat then answers only from the attached file(s), with
citations; follow-ups keep using them. Attachments are private to their chat (other chats don't search them).

OCR engine: **docTR** (fast_base detector + PARSeq recognizer, on the GPU), with **RapidOCR** (CPU) as a fallback.
Set `KB_OCR_ENGINE=doctr|rapidocr` to choose. Benchmark on pages with known text (words recovered):

| Engine | 4 scanned pages | Phone photo | Seconds / page |
|---|---|---|---|
| **docTR (GPU)** | **98.5%** | **97.7%** | **0.6–0.8** |
| RapidOCR (CPU) | 93.9% | 63.4% | 1.3–5.6 |
| Qwen2.5-VL 7B (vision LLM) | 98.0% | 96.9% | 9–14, and it invented and silently dropped text, so it is not used |

Pages are rendered at about 290 dpi (pypdfium2). For PDF sources, choose:

- **Auto** (default for uploads and crawled PDFs): OCR only pages that have no text.
- **Every page**: for PDFs whose text layer is garbled, such as old judgments with a poor earlier OCR.
- **Off**: fastest. The default for the Indian Supreme Court sync, where almost every judgment already has text.

The website crawler can also read PDFs linked from the site. The bulk Supreme Court sync uses RapidOCR on the CPU
(it runs many processes in parallel, and each GPU model copy would not fit).

## Kaggle notebook

`training/kaggle/` holds a self-contained QLoRA notebook that teaches the 1.5B model to answer in its own words
from public datasets (Dolly-15k, Glaive RAG-v1, neural-bridge RAG-12000, Simple Wikipedia), with the same prompt
format and filters as the app. Its output zip unpacks into `data/` and is exported to Ollama from the Training tab.

## Project layout
```
backend/app/   main.py (API) · connectors.py (sources) · knowledge.py (sync) · vectorstore.py (chunk/embed/LanceDB)
               rag.py (retrieve, answer, verify) · prompts.py (shared chat/training prompt) · dataset.py (training data)
               training.py (runs, export, eval) · hardware.py (detection + model fit) · jobs.py · db.py
backend/tests/ unit tests:  .\.venv\Scripts\python -m pytest backend/tests -q
training/      train_qlora.py · export_to_ollama.py
web/           React + Vite UI (Chat, Knowledge, Training, Models)
data/          SQLite, LanceDB, uploads, datasets, runs, logs (created at runtime)
```

## Known limits
- Answer quality depends on the chat model. With 7B models the verifier catches many but not all errors; it
  uses the same model, so a confident misreading can still pass. Citations let you check.
- OCR takes about 1 s per page with docTR on the GPU (5–7 s with RapidOCR on the CPU); very old or blurry scans still
  come out with some errors. Handwriting is not supported well.
  The crawler does not run JavaScript.
- arXiv throttles heavy queries (HTTP 429). Category + date-sorted queries are the worst; title/abstract queries are lighter.
- Wikidata's query service takes 30–80 s for the film query.
- Training and chat share the GPU. Starting a run unloads Ollama models; chatting during training can run out of memory.
- A fine-tuned 1.5B model is faster but less knowledgeable than a 7B base model. Compare them on the Training page before switching.

## License

MIT, see [LICENSE](LICENSE). Content you sync (Wikipedia, court judgments, web pages) keeps its own license; it is
stored only in your local `data/` folder, which is not part of this repository.
