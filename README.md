# KnowBot â€” local RAG chatbot with QLoRA fine-tuning

Runs entirely on your machine: **Ollama** for inference and embeddings, **LanceDB** as the vector database,
**FastAPI** backend, **React** UI, and a real **QLoRA** pipeline (Hugging Face Transformers + PEFT + bitsandbytes)
whose output is converted to GGUF and registered back into Ollama. No paid APIs, no API keys required.

```
                â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Knowledge â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
 Wikipedia â”€â”   â”‚ fetch â†’ hash check â†’ chunk (1.2k)   â”‚
 Oyez â”€â”€â”€â”€â”€â”€â”¤   â”‚ â†’ embed (nomic-embed-text, Ollama)  â”‚â”€â”€â–º SQLite (docs, chunks, URL, license)
 Wikidata â”€â”€â”¤â”€â”€â–ºâ”‚ â†’ upsert only changed documents     â”‚â”€â”€â–º LanceDB (vectors)
 arXiv â”€â”€â”€â”€â”€â”¤   â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
 On-this-dayâ”‚
 Any websiteâ”‚ (robots.txt respected)      question â”€â–º retrieve (vector + keyword re-rank, similarity floor)
 PDF/DOCX â”€â”€â”˜                                     â”‚       nothing relevant? â”€â–º "I don't have informationâ€¦"
                                                  â–¼
                              chat model (Ollama; base or fine-tuned) writes a cited answer
                                                  â–¼
                              verifier: every sentence checked against its cited source;
                              wrong citations corrected, unsupported claims â†’ one rewrite â†’ still bad = flagged
                                                  â–¼
                                       answer + numbered sources (URL, license)
 Training:  chunks â”€â–º teacher model writes Q&A / summaries / detailed answers â”€â–º grounding filters
            â”€â–º chat-format dataset (same prompt as live chat, with distractor sources + refusal cases)
            â”€â–º QLoRA (4-bit NF4 + LoRA) â”€â–º eval on held-out docs â”€â–º merge â”€â–º GGUF â”€â–º `ollama create`
```

## Setup (Windows, PowerShell)

Needs Python 3.12, Node 20+, Ollama, and (for training) an NVIDIA GPU with â‰¥ 6 GB VRAM.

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
.\.venv\Scripts\python -m pip install transformers peft bitsandbytes accelerate datasets pyyaml safetensors sentencepiece fastapi "uvicorn[standard]" httpx lancedb pyarrow trafilatura beautifulsoup4 pypdf python-docx python-multipart psutil numpy defusedxml pytest rapidocr_onnxruntime pypdfium2
```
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
3. **Chat**: concise by default. Say "summarizeâ€¦" or "explain in detailâ€¦", or pick a style. Click a [n] to see
   the source passage, its URL and license. History is saved.
4. **Training**: generate dataset (optionally only from some sources, and/or added to an earlier dataset so a new topic
   doesn't require regenerating everything) â†’ start QLoRA â†’ watch loss â†’ export to Ollama â†’ evaluate base vs fine-tuned â†’
   "Use as default chat model". Runs checkpoint every 25 steps; a stopped run can resume. The adapter is downloadable.

## Knowledge sources (all free; tested 2026-11-24)
| Topic | Source | Key | License / terms |
|---|---|---|---|
| Supreme Court | Oyez API (facts, question, conclusion, votes) | none | CC BY-NC 4.0, non-commercial |
| Supreme Court | CourtListener v4 (full opinions) | free token (`COURTLISTENER_TOKEN`) | public-domain opinions |
| Supreme Court of India | "Indian Supreme Court Judgments" on AWS Open Data (metadata + full English judgment PDFs, 1950â€“present) | none | CC-BY-4.0 (Dattam Labs) |
| Supreme Court of India | Wikipedia landmark cases (Kesavananda Bharati, Puttaswamy, â€¦) | none | CC BY-SA |
| Movies | Wikidata SPARQL (director, cast, genre, date) + Wikipedia article | none | CC0 / CC BY-SA |
| Science, technology | Wikipedia; arXiv API (abstracts) | none | CC BY-SA; arXiv metadata CC0 |
| History | Wikipedia; Wikimedia "On this day" feed | none | CC BY-SA |
| General | Wikipedia (titles, search or category) | none | CC BY-SA |
| Anything | Website crawler: same site, robots.txt + crawl-delay, â‰¥ 1 s per page | â€” | site owner's terms |

Every document stores its URL, license and content hash. Answers cite them.

## Answer rules (how "no fabrication" is enforced)
- Retrieval has a similarity floor. If nothing passes, the bot replies "I don't have information about that in my
  knowledge base." **without calling the model** (unless you tick "allow unverified general knowledge", which is labelled).
- The model is instructed to cite every sentence. A second pass checks each sentence against the sources it cites.
  Correct-but-miscited sentences get the right citation. Unsupported sentences trigger one rewrite. Anything still
  unsupported is shown to you as a warning.
- Answer styles: concise (1â€“3 sentences), summary (bullets), comprehensive (sectioned, cited).

## Web search, typos and follow-ups

Every message first goes through a short cleanup step (the verifier model, about half a second): typos are fixed
("who directd pather panchli?" â†’ "Who directed Pather Panchali?"), follow-ups are turned into full questions ("tell me
more", "who was blamed for it?"), and requests to search the web are spotted, typos included ("serch the web",
"googel it", "look it up onlin").

When you ask for a web search, KnowBot searches, reads the top pages in parallel (robots.txt respected, short
timeouts), answers only from the most relevant passages with links as citations, and runs the same fact-check.
Pages are read for that answer only and are **not** saved to your knowledge base.

- Without a key it searches **Wikipedia live** (its API allows automated use).
- For whole-web search, create a free **Brave Search API** key and set `KB_BRAVE_API_KEY` in `.env`.
- Search-engine result pages (DuckDuckGo, Google, Bing) are not scraped: they block bots or forbid it.

## Scanned PDFs (OCR)

Pages without a usable text layer are rendered at about 290 dpi (pypdfium2) and read with **RapidOCR** (PP-OCR models
on ONNX Runtime): local, CPU-only, no Tesseract install. Choose per source:

- **Auto** (default for uploads and crawled PDFs): OCR only pages that have no text.
- **Every page**: for PDFs whose text layer is garbled, such as old judgments with a poor earlier OCR.
- **Off**: fastest. The default for the Indian Supreme Court sync, where almost every judgment already has text.

Measured on a 300 dpi scan of a Supreme Court page: 93% of words recovered, about 7 s per page. On an old 1962
judgment, fresh OCR fixed errors in the stored text ("Gess-Levy 011 sugar caneâ€¦ Constitution of fadia" â†’
"Cessâ€”Levy on sugar caneâ€¦ Constitution of India"). The website crawler can also read PDFs linked from the site.

## Kaggle notebook

`training/kaggle/` holds a self-contained QLoRA notebook that teaches the 1.5B model to answer in its own words
from public datasets (Dolly-15k, Glaive RAG-v1, neural-bridge RAG-12000, Simple Wikipedia), with the same prompt
format and filters as the app. Its output zip unpacks into `data/` and is exported to Ollama from the Training tab.

## Project layout
```
backend/app/   main.py (API) Â· connectors.py (sources) Â· knowledge.py (sync) Â· vectorstore.py (chunk/embed/LanceDB)
               rag.py (retrieve, answer, verify) Â· prompts.py (shared chat/training prompt) Â· dataset.py (training data)
               training.py (runs, export, eval) Â· hardware.py (detection + model fit) Â· jobs.py Â· db.py
backend/tests/ unit tests:  .\.venv\Scripts\python -m pytest backend/tests -q
training/      train_qlora.py Â· export_to_ollama.py
web/           React + Vite UI (Chat, Knowledge, Training, Models)
data/          SQLite, LanceDB, uploads, datasets, runs, logs (created at runtime)
```

## Known limits
- Answer quality depends on the chat model. With 7B models the verifier catches many but not all errors; it
  uses the same model, so a confident misreading can still pass. Citations let you check.
- OCR (RapidOCR, CPU) takes about 5â€“7 s per scanned page, and very old or blurry scans still come out with some errors.
  The crawler does not run JavaScript.
- arXiv throttles heavy queries (HTTP 429). Category + date-sorted queries are the worst; title/abstract queries are lighter.
- Wikidata's query service takes 30â€“80 s for the film query.
- Training and chat share the GPU. Starting a run unloads Ollama models; chatting during training can run out of memory.
- A fine-tuned 1.5B model is faster but less knowledgeable than a 7B base model. Compare them on the Training page before switching.

## License

MIT, see [LICENSE](LICENSE). Content you sync (Wikipedia, court judgments, web pages) keeps its own license; it is
stored only in your local `data/` folder, which is not part of this repository.
