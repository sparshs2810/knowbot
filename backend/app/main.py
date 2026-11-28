"""KnowBot API. Run: uvicorn app.main:app --port 8000 (from knowbot/backend)."""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import dataset, db, hardware, jobs, knowledge, ollama_client, rag, training, vectorstore
from .config import COURTLISTENER_TOKEN, DEFAULT_CHAT_MODEL, EMBED_MODEL, UPLOAD_DIR, USER_AGENT_IS_DEFAULT, WEB_DIST

app = FastAPI(title="KnowBot", version="0.1")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup() -> None:
    db.conn()
    jobs.mark_orphans()
    # Resumable (bulk) syncs that were cut off by a shutdown continue automatically; others are marked as interrupted.
    for s in db.q("SELECT id, name, config FROM sources WHERE status = 'syncing'"):
        if json.loads(s["config"]).get("skip_existing"):
            _sync_job(s["id"], s["name"])
        else:
            db.ex("UPDATE sources SET status = 'error' WHERE id = ?", (s["id"],))


def _bad(e: Exception, code: int = 400):
    raise HTTPException(code, str(e))


# ---------------------------------------------------------------- system & models

@app.get("/api/status")
def status():
    v = ollama_client.version()
    installed = []
    if v:
        try:
            installed = [m["name"] for m in ollama_client.list_models()]
        except Exception:
            pass
    return {"ollama": v, "ollama_ok": bool(v), "embed_model": EMBED_MODEL,
            "embed_model_installed": any(n.split(":")[0] == EMBED_MODEL.split(":")[0] for n in installed),
            "default_model": db.get_setting("default_model", DEFAULT_CHAT_MODEL), "knowledge": knowledge.stats(),
            "user_agent_is_default": USER_AGENT_IS_DEFAULT, "courtlistener_configured": bool(COURTLISTENER_TOKEN)}


@app.get("/api/hardware")
def get_hardware():
    hw = hardware.detect()
    try:
        installed = {m["name"] for m in ollama_client.list_models()}
    except Exception:
        installed = set()
    return {"hardware": hw, "recommendations": hardware.recommend(hw, installed)}


@app.get("/api/models")
def models():
    try:
        ms = ollama_client.list_models()
    except Exception as e:
        _bad(e, 503)
    running = {m["name"] for m in ollama_client.running_models()}
    out = []
    for m in ms:
        d = m.get("details", {})
        out.append({"name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 2), "family": d.get("family"),
                    "parameter_size": d.get("parameter_size"), "quantization": d.get("quantization_level"),
                    "modified_at": m.get("modified_at"), "loaded": m["name"] in running,
                    "embedding": "bert" in (d.get("family") or "") or "embed" in m["name"],
                    "fine_tuned": m["name"].startswith("knowbot-")})
    default = db.get_setting("default_model", DEFAULT_CHAT_MODEL)
    return {"models": out, "default_model": default, "verifier_model": db.get_setting("verifier_model"),
            "effective_verifier": rag.verifier_model(default)}


class ModelName(BaseModel):
    model: str


@app.post("/api/models/default")
def set_default(body: ModelName):
    db.set_setting("default_model", body.model)
    return {"ok": True}


class OptionalModel(BaseModel):
    model: str | None = None


@app.post("/api/models/verifier")
def set_verifier(body: OptionalModel):
    db.set_setting("verifier_model", body.model or None)
    return {"ok": True}


@app.post("/api/models/pull")
def pull_model(body: ModelName):
    if not re.fullmatch(r"[A-Za-z0-9._/-]+(:[A-Za-z0-9._-]+)?", body.model):
        _bad(ValueError("Invalid model name"))

    def run(job: jobs.Job):
        for ev in ollama_client.pull(body.model):
            if ev.get("total"):
                job.progress(ev.get("completed", 0) / ev["total"], f"{ev.get('status')} {ev.get('completed', 0) / 1e9:.2f}/{ev['total'] / 1e9:.2f} GB")
            else:
                job.progress(0.0, ev.get("status"))
        return {"model": body.model}

    return {"job_id": jobs.start("pull", f"Pull {body.model}", run)}


@app.delete("/api/models/{name:path}")
def delete_model(name: str):
    try:
        ollama_client.delete(name)
    except Exception as e:
        _bad(e)
    return {"ok": True}


# ---------------------------------------------------------------- jobs

@app.get("/api/jobs")
def list_jobs(limit: int = 30, status: str | None = None):
    where = "WHERE status = ?" if status else ""
    rows = db.q(f"SELECT id, kind, title, status, progress, message, created_at, updated_at FROM jobs {where} ORDER BY id DESC LIMIT ?",
                ((status, limit) if status else (limit,)))
    for r in rows:
        r["eta_seconds"] = jobs.eta(r["id"]) if r["status"] == "running" else None
    return rows


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    return j


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: int):
    return {"cancelled": jobs.cancel(job_id)}


# ---------------------------------------------------------------- knowledge

@app.get("/api/knowledge/presets")
def presets():
    return knowledge.PRESETS


@app.get("/api/knowledge/sources")
def sources():
    return {"sources": knowledge.list_sources(), "stats": knowledge.stats()}


class SourceIn(BaseModel):
    kind: str
    name: str
    category: str = "general"
    config: dict = {}
    sync: bool = True


def _sync_job(source_id: int, name: str) -> int:
    return jobs.start("sync", f"Sync: {name}", lambda job: knowledge.sync_source(source_id, job))


@app.post("/api/knowledge/sources")
def add_source(body: SourceIn):
    try:
        sid = knowledge.create_source(body.kind, body.name, body.category, body.config)
    except Exception as e:
        _bad(e)
    return {"id": sid, "job_id": _sync_job(sid, body.name) if body.sync else None}


@app.post("/api/knowledge/presets/{preset_id}")
def add_preset(preset_id: str):
    p = next((p for p in knowledge.PRESETS if p["id"] == preset_id), None)
    if not p:
        raise HTTPException(404, "Preset not found")
    sid = knowledge.create_source(p["kind"], p["name"], p["category"], p["config"])
    return {"id": sid, "job_id": _sync_job(sid, p["name"])}


@app.post("/api/knowledge/upload")
async def upload(file: UploadFile = File(...), category: str = Form("general"), ocr: str = Form("auto")):
    if ocr not in ("auto", "force", "off"):
        _bad(ValueError("ocr must be auto, force or off"))
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in (".pdf", ".docx", ".txt", ".md", ".html", ".htm"):
        _bad(ValueError("Supported: PDF, DOCX, TXT, MD, HTML"))
    safe = re.sub(r"[^A-Za-z0-9._ -]", "_", name)
    dest = UPLOAD_DIR / safe
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    sid = knowledge.create_source("upload", safe, category, {"path": str(dest), "ocr": ocr})
    return {"id": sid, "job_id": _sync_job(sid, safe)}


@app.post("/api/knowledge/sources/{source_id}/sync")
def sync(source_id: int):
    s = db.one("SELECT name FROM sources WHERE id = ?", (source_id,))
    if not s:
        raise HTTPException(404, "Source not found")
    return {"job_id": _sync_job(source_id, s["name"])}


@app.delete("/api/knowledge/sources/{source_id}")
def remove_source(source_id: int):
    knowledge.delete_source(source_id)
    return {"ok": True}


@app.get("/api/knowledge/sources/{source_id}/documents")
def documents(source_id: int):
    return db.q("""SELECT d.id, d.title, d.url, d.license, d.fetched_at, d.updated_at, LENGTH(d.text) AS chars,
                   (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks
                   FROM documents d WHERE d.source_id = ? ORDER BY d.title""", (source_id,))


@app.delete("/api/knowledge/documents/{document_id}")
def remove_document(document_id: int):
    vectorstore.delete_document(document_id)
    db.ex("DELETE FROM documents WHERE id = ?", (document_id,))
    return {"ok": True}


@app.post("/api/knowledge/rebuild")
def rebuild():
    return {"job_id": jobs.start("rebuild", "Rebuild vector index", knowledge.rebuild_index)}


@app.get("/api/knowledge/search")
def search(q: str, mode: str = "concise"):
    return rag.retrieve(q, mode)


# ---------------------------------------------------------------- chat

@app.get("/api/chats")
def chats():
    return db.q("SELECT * FROM chats ORDER BY updated_at DESC LIMIT 200")


@app.get("/api/chats/{chat_id}")
def chat(chat_id: int):
    c = db.one("SELECT * FROM chats WHERE id = ?", (chat_id,))
    if not c:
        raise HTTPException(404, "Chat not found")
    msgs = db.q("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))
    for m in msgs:
        m["citations"], m["flags"] = json.loads(m["citations"]), json.loads(m["flags"])
    ids = json.loads(c.get("attachments") or "[]")
    c["attachments"] = [{"source_id": s["id"], "name": s["name"], "status": s["status"]} for s in
                        db.q(f"SELECT id, name, status FROM sources WHERE id IN ({','.join('?' * len(ids)) or 'NULL'})", ids)]
    return {"chat": c, "messages": msgs}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: int):
    db.ex("DELETE FROM chats WHERE id = ?", (chat_id,))
    return {"ok": True}


class Ask(BaseModel):
    message: str
    chat_id: int | None = None
    model: str | None = None
    mode: str = "auto"
    allow_general: bool = False
    attachments: list[int] | None = None  # source ids of files attached in this chat (None = keep the chat's list)


ATTACH_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".docx", ".txt", ".md"}


@app.post("/api/chat/attachments")
async def attach(file: UploadFile = File(...)):
    """Saves a file attached in chat and reads it (OCR for images and scanned PDF pages) as a private source."""
    name = Path(file.filename or "attachment").name
    if Path(name).suffix.lower() not in ATTACH_EXTS:
        _bad(ValueError("Attach a PDF, an image (PNG, JPG, TIFF, BMP, WEBP), DOCX, TXT or MD file"))
    safe = re.sub(r"[^A-Za-z0-9._ -]", "_", name)
    folder = UPLOAD_DIR / "chat"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{safe}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    sid = knowledge.create_source("upload", safe, "attachment", {"path": str(dest), "ocr": "auto", "title": safe})
    return {"source_id": sid, "name": safe, "job_id": _sync_job(sid, safe)}


@app.post("/api/chat")
def ask(body: Ask):
    text = body.message.strip()
    if not text:
        _bad(ValueError("Empty message"))
    model = body.model or db.get_setting("default_model", DEFAULT_CHAT_MODEL)
    chat_id = body.chat_id or rag.new_chat(text, model)
    if body.attachments is not None:
        ok = {r["id"] for r in db.q(f"SELECT id FROM sources WHERE category = 'attachment' AND id IN "
                                    f"({','.join('?' * len(body.attachments)) or 'NULL'})", body.attachments)}
        db.ex("UPDATE chats SET attachments = ? WHERE id = ?", (json.dumps([i for i in body.attachments if i in ok]), chat_id))
    attached = json.loads((db.one("SELECT attachments FROM chats WHERE id = ?", (chat_id,)) or {}).get("attachments") or "[]")
    history = rag.history_for(chat_id)
    rag.save_message(chat_id, "user", text)

    def stream():
        yield json.dumps({"type": "chat", "chat_id": chat_id}) + "\n"
        try:
            for ev in rag.answer_stream(text, model, body.mode, history, body.allow_general, source_ids=attached or None):
                if ev["type"] == "done":
                    ev["message_id"] = rag.save_message(chat_id, "assistant", ev["content"], ev["mode"], model, ev["citations"], ev["flags"])
                yield json.dumps(ev) + "\n"
        except Exception as e:
            msg = f"Error: {e}"
            rag.save_message(chat_id, "assistant", msg, None, model, [], ["error"])
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# ---------------------------------------------------------------- datasets & training

class DatasetIn(BaseModel):
    max_chunks: int = 150
    qa_per_chunk: int = 2
    refusal_ratio: float = 0.15
    source_ids: list[int] | None = None
    extend: str | None = None


@app.get("/api/datasets")
def datasets():
    return dataset.list_datasets()


@app.post("/api/datasets")
def make_dataset(body: DatasetIn):
    if jobs.is_running("dataset"):
        _bad(RuntimeError("A dataset is already being generated"))
    return {"job_id": jobs.start("dataset", f"Generate dataset ({body.max_chunks} chunks)",
                                 lambda job: dataset.generate(job, body.max_chunks, body.qa_per_chunk, body.refusal_ratio,
                                                              source_ids=body.source_ids, extend=body.extend))}


@app.get("/api/datasets/{name}/samples")
def dataset_samples(name: str):
    try:
        return dataset.samples(name)
    except Exception as e:
        _bad(e)


@app.get("/api/training/bases")
def bases():
    return hardware.FINETUNE_BASES


@app.get("/api/training/runs")
def runs():
    return training.list_runs()


@app.get("/api/training/runs/{run_id}")
def run(run_id: str):
    try:
        return training.get_run(run_id)
    except (ValueError, FileNotFoundError) as e:
        _bad(e, 404)


class TrainIn(BaseModel):
    dataset: str
    config: dict = {}


@app.post("/api/training/runs")
def start_run(body: TrainIn):
    try:
        return training.start(body.dataset, body.config)
    except Exception as e:
        _bad(e)


@app.post("/api/training/runs/{run_id}/stop")
def stop_run(run_id: str):
    return {"stopped": training.stop(run_id)}


@app.post("/api/training/runs/{run_id}/resume")
def resume_run(run_id: str):
    try:
        return training.resume(run_id)
    except Exception as e:
        _bad(e)


class ExportIn(BaseModel):
    tag: str


@app.post("/api/training/runs/{run_id}/export")
def export_run(run_id: str, body: ExportIn):
    return {"job_id": jobs.start("export", f"Export {run_id} -> {body.tag}", lambda job: training.export(run_id, body.tag, job))}


@app.get("/api/training/runs/{run_id}/adapter.zip")
def adapter_zip(run_id: str):
    p = training.run_dir(run_id) / "adapter.zip"
    if not p.exists():
        raise HTTPException(404, "Export the run first to create the adapter zip")
    return FileResponse(p, filename=f"{run_id}-lora-adapter.zip")


class EvalIn(BaseModel):
    dataset: str
    models: list[str]
    limit: int = 60
    run_id: str | None = None


@app.post("/api/training/evaluate")
def evaluate(body: EvalIn):
    return {"job_id": jobs.start("eval", f"Evaluate {', '.join(body.models)}",
                                 lambda job: training.evaluate(body.dataset, body.models, job, body.limit, body.run_id))}


# ---------------------------------------------------------------- built web UI (production mode)

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = WEB_DIST / path
        return FileResponse(f if path and f.is_file() and WEB_DIST in f.resolve().parents else WEB_DIST / "index.html")
