"""QLoRA fine-tuning (Hugging Face transformers + PEFT + bitsandbytes), sized for an 8 GB NVIDIA GPU.

- Base weights in 4-bit NF4 with double quantization; LoRA on all attention + MLP projections
- Loss on assistant tokens only (prompt/sources are masked)
- Gradient checkpointing, paged 8-bit AdamW, cosine schedule, bf16 when supported
- Periodic checkpoints (resumable), eval loss on the validation split, best checkpoint kept
- Writes <run>/run.json (status), <run>/metrics.jsonl (one line per log step) and <run>/adapter (final LoRA adapter)

Usage:
  python train_qlora.py --dataset <dataset dir> --run-dir <run dir> --config '{"base_model": "...", "epochs": 2, ...}'
  python train_qlora.py --run-dir <existing run dir> --resume
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

DEFAULTS = {
    "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    # batch 1 x accum 16: RAG prompts (3-5 sources) are long; batch 2 peaked at 8.65 GB on an 8 GB card (spilled to shared RAM).
    "learning_rate": 2e-4, "epochs": 2, "batch_size": 1, "grad_accum": 16, "max_len": 2048, "warmup_ratio": 0.03,
    "logging_steps": 5, "eval_steps": 25, "save_steps": 25, "save_total_limit": 3, "seed": 42, "max_steps": -1,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run.json"

    if args.resume:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = meta["config"]
        dataset = Path(meta["dataset_dir"])
    else:
        cfg = {**DEFAULTS, **json.loads(args.config)}
        dataset = args.dataset
        meta = {"run_id": run_dir.name, "config": cfg, "dataset_dir": str(dataset), "created_at": now()}
    meta.update({"status": "starting", "pid": os.getpid(), "started_at": now(), "finished_at": None, "error": None})

    def save():
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    save()
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback,
                                  TrainingArguments, set_seed)

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available: QLoRA needs an NVIDIA GPU and the CUDA build of PyTorch.")
        set_seed(cfg["seed"])
        gpu = torch.cuda.get_device_properties(0)
        meta.update({"gpu": {"name": gpu.name, "vram_gb": round(gpu.total_memory / 1e9, 1)}, "torch": torch.__version__, "status": "loading"})
        save()

        tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        bf16 = torch.cuda.is_bf16_supported()
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
        model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map={"": 0},
                                                     dtype=torch.bfloat16 if bf16 else torch.float16, attn_implementation="sdpa")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                                                 bias="none", task_type="CAUSAL_LM", target_modules=cfg["target_modules"]))
        trainable, total = model.get_nb_trainable_parameters()
        meta.update({"trainable_params": trainable, "total_params": total})

        def feats(ex: dict) -> dict:
            msgs = [{"role": m["role"], "content": m["content"]} for m in ex["messages"]]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = prompt + msgs[-1]["content"] + tok.eos_token
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = tok(full, add_special_tokens=False)["input_ids"]
            if len(ids) > cfg["max_len"]:  # too long: drop rather than truncate the answer away
                return {}
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + ids[len(p_ids):]}

        def to_ds(rows):
            f = [x for x in (feats(r) for r in rows) if x]
            return Dataset.from_list(f), len(rows) - len(f)

        train_ds, skipped_t = to_ds(read_jsonl(dataset / "train.jsonl"))
        val_ds, skipped_v = to_ds(read_jsonl(dataset / "val.jsonl"))
        meta["dataset"] = {"train_examples": len(train_ds), "val_examples": len(val_ds), "skipped_too_long": skipped_t + skipped_v}
        if len(train_ds) == 0:
            raise RuntimeError("No training examples fit max_len")

        def collate(batch):
            n = max(len(b["input_ids"]) for b in batch)
            pad = tok.pad_token_id
            return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
                    "attention_mask": torch.tensor([b["attention_mask"] + [0] * (n - len(b["attention_mask"])) for b in batch]),
                    "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])}

        steps_per_epoch = math.ceil(len(train_ds) / (cfg["batch_size"] * cfg["grad_accum"]))
        total_steps = cfg["max_steps"] if cfg["max_steps"] > 0 else steps_per_epoch * cfg["epochs"]
        meta.update({"total_steps": total_steps, "status": "training"})
        save()

        class Metrics(TrainerCallback):
            def on_log(self, a, state, control, logs=None, **kw):
                if not logs:
                    return
                row = {"step": state.global_step, "epoch": round(state.epoch or 0, 3), "ts": now()}
                for k in ("loss", "eval_loss", "learning_rate", "grad_norm"):
                    if k in logs:
                        row[k] = float(logs[k])
                row["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

        targs = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"), num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
            per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["learning_rate"], lr_scheduler_type="cosine",
            warmup_steps=max(1, math.ceil(cfg["warmup_ratio"] * total_steps)), logging_steps=cfg["logging_steps"],
            eval_strategy="steps", eval_steps=cfg["eval_steps"], save_strategy="steps", save_steps=cfg["save_steps"],
            save_total_limit=cfg["save_total_limit"], load_best_model_at_end=True, metric_for_best_model="eval_loss",
            greater_is_better=False, bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, optim="paged_adamw_8bit", dataloader_num_workers=0,
            report_to=[], seed=cfg["seed"])
        trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate, callbacks=[Metrics()])
        ckpt = None
        if args.resume:
            ckpts = sorted((run_dir / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
            ckpt = str(ckpts[-1]) if ckpts else None
            meta["resumed_from"] = ckpt
        t0 = time.time()
        trainer.train(resume_from_checkpoint=ckpt)
        final = trainer.evaluate()
        adapter = run_dir / "adapter"
        trainer.model.save_pretrained(str(adapter))
        tok.save_pretrained(str(adapter))
        meta.update({"status": "finished", "finished_at": now(), "train_seconds": round(time.time() - t0),
                     "final_eval_loss": float(final.get("eval_loss", float("nan"))), "adapter_dir": str(adapter),
                     "best_checkpoint": trainer.state.best_model_checkpoint,
                     "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        print(f"Done. Adapter: {adapter}. Final eval loss {meta['final_eval_loss']:.4f}", flush=True)
    except BaseException as e:
        meta.update({"status": "failed", "finished_at": now(), "error": f"{type(e).__name__}: {e}"})
        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        save()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
