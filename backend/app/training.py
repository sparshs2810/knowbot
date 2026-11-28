"""Launch and monitor QLoRA runs (separate processes), export to Ollama, and evaluate models on held-out data."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from . import db, ollama_client, prompts
from .config import LLAMA_CPP_DIR, LOG_DIR, NUM_CTX, RUNS_DIR, TRAIN_PYTHON, TRAINING_DIR
from .dataset import dataset_dir
from .hardware import FINETUNE_BASES
from .jobs import Job

_CREATE_FLAGS = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0


def run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"run-\d{8}-\d{6}", run_id):
        raise ValueError("Bad run id")
    return RUNS_DIR / run_id


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _read(run: Path) -> dict:
    meta = json.loads((run / "run.json").read_text(encoding="utf-8")) if (run / "run.json").exists() else {"run_id": run.name, "status": "starting"}
    # A run whose process is gone but never reached finished/failed was killed (stopped, crash, reboot).
    if meta.get("status") in ("starting", "loading", "training") and not _alive(meta.get("pid")):
        # Before the trainer writes run.json there is no pid yet: measure from the run folder's creation instead.
        started = (run / "run.json").stat().st_mtime if (run / "run.json").exists() else run.stat().st_mtime
        if time.time() - started > 20:
            meta["status"] = "stopped"
    exp = run / "export.json"
    meta["export"] = json.loads(exp.read_text(encoding="utf-8")) if exp.exists() else None
    meta["has_checkpoints"] = any((run / "checkpoints").glob("checkpoint-*")) if (run / "checkpoints").exists() else False
    meta["has_adapter"] = (run / "adapter" / "adapter_model.safetensors").exists()
    evals = sorted(run.glob("eval-*.json"))
    meta["evals"] = [json.loads(e.read_text(encoding="utf-8")) for e in evals]
    return meta


def list_runs() -> list[dict]:
    return [_read(d) for d in sorted(RUNS_DIR.glob("run-*"), reverse=True) if d.is_dir()]


def get_run(run_id: str) -> dict:
    run = run_dir(run_id)
    meta = _read(run)
    m = run / "metrics.jsonl"
    meta["metrics"] = [json.loads(l) for l in m.read_text(encoding="utf-8").splitlines() if l.strip()] if m.exists() else []
    log = run / "train.log"
    meta["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-5000:] if log.exists() else ""
    return meta


def _active() -> dict | None:
    return next((r for r in list_runs() if r.get("status") in ("starting", "loading", "training")), None)


def _spawn(args: list[str], log_path: Path) -> int:
    log = log_path.open("ab")
    p = subprocess.Popen([TRAIN_PYTHON, "-u", *args], cwd=str(TRAINING_DIR), stdout=log, stderr=subprocess.STDOUT,
                         creationflags=_CREATE_FLAGS)
    return p.pid


def start(dataset: str, config: dict) -> dict:
    if _active():
        raise RuntimeError("A training run is already in progress (one GPU job at a time).")
    ds = dataset_dir(dataset)
    if not (ds / "train.jsonl").exists():
        raise ValueError("Dataset not found")
    allowed = {"base_model", "epochs", "learning_rate", "lora_r", "lora_alpha", "lora_dropout", "batch_size", "grad_accum", "max_len", "max_steps",
               "eval_steps", "save_steps"}
    cfg = {k: v for k, v in config.items() if k in allowed and v not in (None, "")}
    if cfg.get("base_model") and cfg["base_model"] not in {b["hf_id"] for b in FINETUNE_BASES}:
        raise ValueError("Unsupported base model")
    run = RUNS_DIR / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    ollama_client.unload_all()  # chat models in VRAM would push training out of memory
    pid = _spawn(["train_qlora.py", "--dataset", str(ds), "--run-dir", str(run), "--config", json.dumps(cfg)], run / "train.log")
    return {"run_id": run.name, "pid": pid}


def resume(run_id: str) -> dict:
    if _active():
        raise RuntimeError("A training run is already in progress.")
    run = run_dir(run_id)
    ollama_client.unload_all()
    pid = _spawn(["train_qlora.py", "--run-dir", str(run), "--resume"], run / "train.log")
    return {"run_id": run_id, "pid": pid}


def stop(run_id: str) -> bool:
    meta = _read(run_dir(run_id))
    pid = meta.get("pid")
    if not _alive(pid):
        return False
    for p in [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]:
        try:
            p.kill()
        except psutil.Error:
            pass
    path = run_dir(run_id) / "run.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    m.update({"status": "stopped", "finished_at": db.now()})
    path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return True


def export(run_id: str, tag: str, job: Job) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*(:[a-z0-9._-]+)?", tag):
        raise ValueError("Ollama tag must be lowercase letters, digits, . _ - and an optional :version")
    run = run_dir(run_id)
    meta = _read(run)
    if not meta["has_adapter"]:
        raise RuntimeError("This run has no finished adapter to export.")
    base = next((b for b in FINETUNE_BASES if b["hf_id"] == meta["config"]["base_model"]), None)
    if not base:
        raise RuntimeError("Unknown base model")
    installed = {m["name"] for m in ollama_client.list_models()}
    if base["ollama_template_from"] not in installed:
        job.progress(0.02, f"Pulling {base['ollama_template_from']} (needed for its chat template)")
        for _ in ollama_client.pull(base["ollama_template_from"]):
            job.check()
    log_path = LOG_DIR / f"job-{job.id}.log"
    with log_path.open("ab") as log:
        p = subprocess.Popen([TRAIN_PYTHON, "-u", "export_to_ollama.py", "--run", str(run), "--tag", tag, "--base-ollama",
                              base["ollama_template_from"], "--llama-cpp", str(LLAMA_CPP_DIR)],
                             cwd=str(TRAINING_DIR), stdout=log, stderr=subprocess.STDOUT, creationflags=_CREATE_FLAGS)
        steps = {"[1/4]": 0.1, "[2/4]": 0.2, "[3/4]": 0.5, "[4/4]": 0.8}
        while p.poll() is None:
            time.sleep(2)
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            pct = max([v for k, v in steps.items() if k in txt] or [0.05])
            try:
                job.progress(pct, txt.strip().splitlines()[-1][:200] if txt.strip() else "Starting export")
            except Exception:
                p.kill()
                raise
    if p.returncode != 0:
        raise RuntimeError("Export failed; see the job log")
    return json.loads((run / "export.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- evaluation

def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"\[\d+\]", "", s.lower()))


def _f1(pred: str, ref: str) -> float:
    p, r = _tokens(pred), _tokens(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _sources_from_prompt(user_msg: str) -> list[dict]:
    """Recovers the numbered sources from a chat prompt ("[n] Title\\ntext" blocks)."""
    body = user_msg.split("Sources:\n", 1)[-1].split("\n\nQuestion: ", 1)[0]
    parts = re.split(r"(?:^|\n\n)\[(\d+)\] ", body)
    out = []
    for i in range(1, len(parts) - 1, 2):
        title, _, text = parts[i + 1].partition("\n")
        out.append({"title": title, "text": text})
    return out


def evaluate(dataset: str, models: list[str], job: Job, limit: int = 60, run_id: str | None = None) -> dict:
    from .config import TEACHER_MODEL
    from .dataset import copy_rate
    from .rag import verify
    verifier = TEACHER_MODEL
    """Runs each model on the held-out eval set through the exact chat prompt and scores grounding behaviour."""
    path = dataset_dir(dataset) / "eval.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()][:limit]
    if not rows:
        raise RuntimeError("Eval set is empty (dataset too small)")
    results = {}
    total = len(rows) * len(models)
    done = 0
    for model in models:
        stats = {"answerable": 0, "cited_correctly": 0, "any_citation": 0, "false_refusals": 0, "f1_sum": 0.0,
                 "unanswerable": 0, "correct_refusals": 0, "words_sum": 0, "seconds": 0.0, "copy_sum": 0.0,
                 "claims": 0, "claims_supported": 0}
        samples = []
        for r in rows:
            job.progress(done / total, f"{model}: {r['question'][:60]}")
            done += 1
            msgs = [{"role": "system", "content": prompts.SYSTEM}, *r["messages"][1:]]  # same (current) instructions for every model
            t0 = time.time()
            out = ollama_client.chat(model, msgs, options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 300})
            stats["seconds"] += time.time() - t0
            stats["words_sum"] += len(out.split())
            if r["kind"] == "refusal":
                stats["unanswerable"] += 1
                stats["correct_refusals"] += prompts.is_refusal(out)
            else:
                stats["answerable"] += 1
                cited = prompts.cited_numbers(out)
                stats["any_citation"] += bool(cited)
                gold = r.get("gold") or ([r["gold_n"]] if r.get("gold_n") else [])  # true source position(s)
                stats["cited_correctly"] += bool(set(gold) & set(cited))
                stats["false_refusals"] += prompts.is_refusal(out)
                stats["f1_sum"] += _f1(out, r.get("reference") or "")
                if not prompts.is_refusal(out):
                    sources_text = msgs[-1]["content"].split("\n\nQuestion: ", 1)[0]
                    stats["copy_sum"] += copy_rate(out, sources_text)
                    chunks = _sources_from_prompt(msgs[-1]["content"])
                    checks = verify(out, chunks, verifier) if chunks else []
                    stats["claims"] += len(checks)
                    stats["claims_supported"] += sum(c["supported"] for c in checks)
            if len(samples) < 6:
                samples.append({"question": r["question"], "kind": r["kind"], "reference": r.get("reference"), "output": out})
        a, u, n = max(1, stats["answerable"]), max(1, stats["unanswerable"]), max(1, len(rows))
        results[model] = {
            "n": len(rows),
            "citation_rate": round(stats["any_citation"] / a, 3),
            "correct_source_rate": round(stats["cited_correctly"] / a, 3),
            "answer_f1": round(stats["f1_sum"] / a, 3),
            "false_refusal_rate": round(stats["false_refusals"] / a, 3),
            "refusal_accuracy": round(stats["correct_refusals"] / u, 3) if stats["unanswerable"] else None,
            "copy_rate": round(stats["copy_sum"] / max(1, stats["answerable"] - stats["false_refusals"]), 3),
            "faithfulness": round(stats["claims_supported"] / stats["claims"], 3) if stats["claims"] else None,
            "avg_words": round(stats["words_sum"] / n, 1),
            "avg_seconds": round(stats["seconds"] / n, 2),
            "samples": samples,
        }
    report = {"dataset": dataset, "models": models, "created_at": db.now(), "results": results}
    target = run_dir(run_id) if run_id else dataset_dir(dataset)
    (target / f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
