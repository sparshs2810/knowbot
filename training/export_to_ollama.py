"""Export a trained run: zip the LoRA adapter, merge it into the base model, convert to GGUF, and `ollama create` it.

Ollama runs GGUF; the merged model is converted with llama.cpp's convert_hf_to_gguf.py (Python only, nothing compiled).
The chat template is copied from the matching base model already in Ollama, so prompts are formatted identically.

Usage:
  python export_to_ollama.py --run <run dir> --tag knowbot-qwen1.5b:v1 --base-ollama qwen2.5:1.5b-instruct --llama-cpp <dir>
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def ollama(*args: str) -> str:
    exe = shutil.which("ollama")
    if not exe:
        raise SystemExit("ollama is not on PATH")
    r = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"ollama {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-ollama", required=True, help="Ollama model whose chat template is reused, e.g. qwen2.5:1.5b-instruct")
    ap.add_argument("--gguf-type", default="q8_0", choices=["q8_0", "f16", "bf16"])
    ap.add_argument("--llama-cpp", type=Path, required=True)
    args = ap.parse_args()

    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    adapter = args.run / "adapter"
    if not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"No trained adapter in {adapter}")

    print("[1/4] Zipping adapter for download/sharing ...", flush=True)
    shutil.make_archive(str(args.run / "adapter"), "zip", adapter)

    print(f"[2/4] Merging adapter into {run['config']['base_model']} (fp16, CPU) ...", flush=True)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    merged = args.run / "merged"
    base = AutoModelForCausalLM.from_pretrained(run["config"]["base_model"], dtype=torch.float16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(merged))
    del model, base

    gguf = args.run / f"model-{args.gguf_type}.gguf"
    print(f"[3/4] Converting to GGUF ({args.gguf_type}) ...", flush=True)
    conv = args.llama_cpp / "convert_hf_to_gguf.py"
    if not conv.exists():
        raise SystemExit(f"{conv} not found. Clone llama.cpp there and `pip install {args.llama_cpp / 'gguf-py'}`.")
    r = subprocess.run([sys.executable, str(conv), str(merged), "--outtype", args.gguf_type, "--outfile", str(gguf)])
    if r.returncode != 0:
        raise SystemExit("GGUF conversion failed")

    print(f"[4/4] ollama create {args.tag} ...", flush=True)
    template = ollama("show", args.base_ollama, "--template").strip()
    mf = args.run / "Modelfile"
    mf.write_text(f'FROM {gguf.resolve().as_posix()}\nTEMPLATE """{template}"""\n'
                  'PARAMETER stop "<|im_start|>"\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0.1\n', encoding="utf-8")
    print(ollama("create", args.tag, "-f", str(mf)), flush=True)
    shutil.rmtree(merged, ignore_errors=True)  # large; the GGUF and adapter are kept

    export = {"exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ollama_tag": args.tag, "gguf": str(gguf),
              "gguf_type": args.gguf_type, "adapter_zip": str(args.run / "adapter.zip"), "template_from": args.base_ollama}
    (args.run / "export.json").write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(f"Done. '{args.tag}' is now available in Ollama.", flush=True)


if __name__ == "__main__":
    main()
