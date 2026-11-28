"""Paths and settings. Values come from environment variables or knowbot/.env (KEY=VALUE lines)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # knowbot/


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

DATA_DIR = Path(os.getenv("KB_DATA_DIR", str(ROOT / "data")))
DB_PATH = DATA_DIR / "knowbot.sqlite"
VECTOR_DIR = DATA_DIR / "vectors"
UPLOAD_DIR = DATA_DIR / "uploads"
DATASET_DIR = DATA_DIR / "datasets"
RUNS_DIR = DATA_DIR / "runs"
LOG_DIR = DATA_DIR / "logs"
for _d in (DATA_DIR, VECTOR_DIR, UPLOAD_DIR, DATASET_DIR, RUNS_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.getenv("KB_EMBED_MODEL", "nomic-embed-text")
DEFAULT_CHAT_MODEL = os.getenv("KB_CHAT_MODEL", "qwen2.5:7b")
# One context size for every Ollama call: a request with a different num_ctx makes Ollama reload the model (6-12 s).
NUM_CTX = int(os.getenv("KB_NUM_CTX", "8192"))
TEACHER_MODEL = os.getenv("KB_TEACHER_MODEL", "qwen2.5:7b")  # writes training Q&A from your sources
# Wikimedia's User-Agent policy wants "<client>/<version> (<contact URL or email>) <library>/<version>"; generic UAs get 403.
# Set KB_USER_AGENT with your own contact details (e.g. your email or site) — recommended for anything beyond light use.
USER_AGENT_IS_DEFAULT = "KB_USER_AGENT" not in os.environ
USER_AGENT = os.getenv("KB_USER_AGENT", "KnowBot/0.1 (https://www.mediawiki.org/wiki/API:Etiquette; self-hosted personal assistant) python-httpx/0.28")
COURTLISTENER_TOKEN = os.getenv("COURTLISTENER_TOKEN", "")
# Live web search in chat. With a Brave Search API key (free tier, set it yourself in .env) it searches the whole web;
# without one it searches Wikipedia live. DuckDuckGo/Google/Bing result pages are not scraped (they block bots).
BRAVE_API_KEY = os.getenv("KB_BRAVE_API_KEY", "")

TRAINING_DIR = ROOT / "training"
TRAIN_PYTHON = os.getenv("KB_TRAIN_PYTHON", sys.executable)
LLAMA_CPP_DIR = Path(os.getenv("KB_LLAMA_CPP", str(TRAINING_DIR / "tools" / "llama.cpp")))

WEB_DIST = ROOT / "web" / "dist"
