"""Thin client for the local Ollama HTTP API."""
from __future__ import annotations

import json
from typing import Any, Iterator

import httpx

from .config import OLLAMA_URL

_TIMEOUT = httpx.Timeout(connect=5, read=600, write=60, pool=5)


class OllamaError(RuntimeError):
    pass


def _check(r: httpx.Response) -> httpx.Response:
    if r.status_code >= 400:
        try:
            msg = r.json().get("error", r.text)
        except Exception:
            msg = r.text
        raise OllamaError(f"Ollama {r.status_code}: {msg}")
    return r


def version() -> str | None:
    try:
        return httpx.get(f"{OLLAMA_URL}/api/version", timeout=3).json().get("version")
    except Exception:
        return None


def list_models() -> list[dict[str, Any]]:
    r = _check(httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10))
    return r.json().get("models", [])


def running_models() -> list[dict[str, Any]]:
    try:
        return httpx.get(f"{OLLAMA_URL}/api/ps", timeout=5).json().get("models", [])
    except Exception:
        return []


def show(model: str) -> dict[str, Any]:
    return _check(httpx.post(f"{OLLAMA_URL}/api/show", json={"model": model}, timeout=30)).json()


def unload_all() -> list[str]:
    """Frees GPU memory held by Ollama (needed before QLoRA training on an 8 GB card)."""
    names = [m["name"] for m in running_models()]
    for n in names:
        try:
            httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": n, "keep_alive": 0}, timeout=30)
        except Exception:
            pass
    return names


def delete(model: str) -> None:
    _check(httpx.request("DELETE", f"{OLLAMA_URL}/api/delete", json={"model": model}, timeout=60))


def pull(model: str) -> Iterator[dict[str, Any]]:
    with httpx.stream("POST", f"{OLLAMA_URL}/api/pull", json={"model": model, "stream": True}, timeout=_TIMEOUT) as r:
        if r.status_code >= 400:
            r.read()
            _check(r)
        for line in r.iter_lines():
            if line:
                d = json.loads(line)
                if "error" in d:
                    raise OllamaError(d["error"])
                yield d


def embed(model: str, texts: list[str]) -> list[list[float]]:
    r = _check(httpx.post(f"{OLLAMA_URL}/api/embed", json={"model": model, "input": texts, "truncate": True}, timeout=_TIMEOUT))
    return r.json()["embeddings"]


def chat(model: str, messages: list[dict], options: dict | None = None, fmt: Any = None, keep_alive: str = "10m") -> str:
    body: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options or {}, "keep_alive": keep_alive}
    if fmt is not None:
        body["format"] = fmt
    r = _check(httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=_TIMEOUT))
    return r.json()["message"]["content"]


def chat_stream(model: str, messages: list[dict], options: dict | None = None) -> Iterator[dict[str, Any]]:
    body = {"model": model, "messages": messages, "stream": True, "options": options or {}, "keep_alive": "10m"}
    with httpx.stream("POST", f"{OLLAMA_URL}/api/chat", json=body, timeout=_TIMEOUT) as r:
        if r.status_code >= 400:
            r.read()
            _check(r)
        for line in r.iter_lines():
            if line:
                d = json.loads(line)
                if "error" in d:
                    raise OllamaError(d["error"])
                yield d
