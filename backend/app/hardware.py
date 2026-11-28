"""Detect local hardware and recommend Ollama models that fit it."""
from __future__ import annotations

import platform
import shutil
import subprocess

import psutil

from .config import DATA_DIR

# Approximate download sizes of Ollama's default (mostly Q4_K_M) tags. VRAM need ~= size + ~1 GB for context.
CATALOG = [
    {"name": "qwen2.5:1.5b-instruct", "params": "1.5B", "size_gb": 1.0, "use": "Fast; default QLoRA base (Qwen/Qwen2.5-1.5B-Instruct)", "finetune_base": "Qwen/Qwen2.5-1.5B-Instruct"},
    {"name": "qwen2.5:3b", "params": "3B", "size_gb": 1.9, "use": "Fast, better reasoning; QLoRA base option", "finetune_base": "Qwen/Qwen2.5-3B-Instruct"},
    {"name": "llama3.2:3b", "params": "3B", "size_gb": 2.0, "use": "Fast general chat"},
    {"name": "phi4-mini", "params": "3.8B", "size_gb": 2.5, "use": "Small, strong at reasoning"},
    {"name": "gemma3:4b", "params": "4B", "size_gb": 3.3, "use": "Small, good writing"},
    {"name": "qwen2.5:7b", "params": "7B", "size_gb": 4.7, "use": "Best fit for 8 GB RAG: follows citation rules well", "rag_rank": 3},
    {"name": "llama3.1:8b", "params": "8B", "size_gb": 4.9, "use": "Strong general chat", "rag_rank": 2},
    {"name": "qwen3:8b", "params": "8B", "size_gb": 5.2, "use": "Strong; thinking mode makes it slower and wordier"},
    {"name": "mistral-nemo", "params": "12B", "size_gb": 7.1, "use": "Long context; tight fit on 8 GB"},
    {"name": "gemma3:12b", "params": "12B", "size_gb": 8.1, "use": "Higher quality; needs >8 GB or partial CPU offload"},
    {"name": "qwen2.5:14b", "params": "14B", "size_gb": 9.0, "use": "Higher quality; needs ~10 GB VRAM"},
    {"name": "qwen2.5:32b", "params": "32B", "size_gb": 20.0, "use": "Near-frontier local; needs 24 GB VRAM"},
]

# QLoRA (4-bit base + LoRA r=16, batch 2, 1536 tokens, gradient checkpointing). 1.5B was measured at 6.25 GB peak on an RTX 5060.
FINETUNE_BASES = [
    {"hf_id": "Qwen/Qwen2.5-1.5B-Instruct", "ollama_template_from": "qwen2.5:1.5b-instruct", "vram_gb": 6.5, "note": "Measured 6.25 GB peak on an 8 GB RTX 5060"},
    {"hf_id": "Qwen/Qwen2.5-3B-Instruct", "ollama_template_from": "qwen2.5:3b", "vram_gb": 8.0, "note": "Estimate; use batch 1 + max_len 1024 on 8 GB"},
]


def _gpus() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append({"vendor": "NVIDIA", "name": parts[0], "vram_gb": round(float(parts[1]) / 1024, 1),
                         "vram_used_gb": round(float(parts[2]) / 1024, 1), "driver": parts[3], "compute_capability": parts[4], "cuda": True})
    return gpus


def _cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            if out:
                return out.splitlines()[0]
        except Exception:
            pass
    return platform.processor() or platform.machine()


def detect() -> dict:
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(DATA_DIR)
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": _cpu_name(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_gb": round(vm.total / 1e9, 1),
        "ram_available_gb": round(vm.available / 1e9, 1),
        "disk_free_gb": round(du.free / 1e9, 1),
        "gpus": _gpus(),
    }


def recommend(hw: dict, installed: set[str]) -> dict:
    vram = max((g["vram_gb"] for g in hw["gpus"]), default=0.0)
    ram = hw["ram_gb"]
    models = []
    for m in CATALOG:
        need = m["size_gb"] + 1.0
        if vram and need <= vram:
            fit, label = "gpu", "Runs fully on GPU"
        elif vram and need <= vram * 1.5 and need <= vram + ram * 0.5:
            fit, label = "partial", "Partly on CPU (noticeably slower)"
        elif not vram and need <= ram * 0.5:
            fit, label = "cpu", "CPU only (slow)"
        else:
            fit, label = "too_large", "Too large for practical use here"
        models.append({**m, "fit": fit, "fit_label": label, "installed": m["name"] in installed or f"{m['name']}:latest" in installed})
    gpu_fits = [m for m in models if m["fit"] == "gpu"]
    best = max(gpu_fits, key=lambda m: (m.get("rag_rank", 0), m["size_gb"]))["name"] if gpu_fits else "qwen2.5:1.5b-instruct"
    bases = [{**b, "fits": bool(vram) and b["vram_gb"] <= vram} for b in FINETUNE_BASES]
    can_train = bool(hw["gpus"]) and vram >= 6
    return {
        "best_chat_model": best,
        "models": models,
        "finetune_bases": bases,
        "can_finetune": can_train,
        "finetune_note": "QLoRA needs an NVIDIA GPU with CUDA and >= 6 GB VRAM." if not can_train else
                         f"{vram} GB VRAM: QLoRA of 1.5B-3B models is supported.",
    }
