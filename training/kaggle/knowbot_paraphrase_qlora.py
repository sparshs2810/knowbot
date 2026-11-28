"""KnowBot paraphrase fine-tune (QLoRA) — self-contained, made for a Kaggle notebook with a T4 GPU and internet on.

Teaches Qwen2.5-1.5B-Instruct to answer from numbered sources IN ITS OWN WORDS, citing [n] after every sentence, refusing
when the sources do not cover the question, and never speaking as a witness ("I", "my", "our").

Public datasets (downloaded from Hugging Face at run time):
  databricks/databricks-dolly-15k   CC-BY-SA-3.0  human answers to questions about a given text
  glaiveai/RAG-v1                   Apache-2.0    multi-document answers with citations ("Grounded" rows only)
  neural-bridge/rag-dataset-12000   Apache-2.0    question + passage + answer
  embedding-data/simple-wiki        MIT           sentence -> plainer rewrite
Every answer is filtered: <= 35% of its 5-word runs copied from the sources, no numbers missing from the sources,
no "the passage says", no first-person voice. The prompt format is byte-for-byte KnowBot's (backend/app/prompts.py).

Output: /kaggle/working/knowbot_para1.zip = run/ (run.json, metrics.jsonl, adapter/) + dataset/ (train/val/eval.jsonl,
info.json). Unzip into knowbot/data/runs and knowbot/data/datasets, then export to Ollama from KnowBot.

Set KB_DRY_RUN=1 to only build a small dataset (streaming, no GPU, no training) for checking.
"""
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone

# Kaggle's "GPU T4 x2" shows two GPUs. With both visible, the HF Trainer wraps the single-GPU 4-bit model in
# DataParallel, which copies it to the second GPU every step and is many times slower. Use exactly one GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
DRY = os.environ.get("KB_DRY_RUN") == "1"
CFG = {
    "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
    "n_dolly": 1200, "n_glaive": 1200, "n_neural_bridge": 1000, "n_simple_wiki": 400, "refusal_ratio": 0.12,
    "max_copy": 0.35, "max_source_chars": 1500, "val_frac": 0.05,
    "epochs": 1, "learning_rate": 2e-4, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "batch_size": 1, "grad_accum": 16, "max_len": 2048, "warmup_ratio": 0.03, "eval_steps": 50, "logging_steps": 1,
    "max_hours": 10.5, "seed": 42,
}
if DRY:
    CFG.update({"n_dolly": 60, "n_glaive": 60, "n_neural_bridge": 60, "n_simple_wiki": 30})
OUT = os.environ.get("KB_OUT", "/kaggle/working")
RUN_ID = datetime.now().strftime("run-%Y%m%d-%H%M%S")
DS_ID = datetime.now().strftime("ds-%Y%m%d-%H%M%S")
RUN_DIR, DS_DIR = os.path.join(OUT, "knowbot_para1", "run"), os.path.join(OUT, "knowbot_para1", "dataset")
rng = random.Random(CFG["seed"])


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ KnowBot prompt format (copied from prompts.py)
REFUSAL = "I don't have information about that in my knowledge base."
SYSTEM = (
    "You are KnowBot, a careful research assistant. Answer ONLY from the numbered sources given in the user message.\n"
    "Rules:\n"
    "1. Every factual sentence must end with the source number(s) it came from, like [1] or [2][3].\n"
    "2. Never use outside knowledge and never guess. If the sources do not contain the answer, reply exactly: "
    f"\"{REFUSAL}\"\n"
    "3. If the sources only partly answer, give the supported part and say what is missing.\n"
    "4. Read and understand the sources, then answer in your own words: explain and connect the facts clearly instead of "
    "copying sentences. Quote only exact names, legal terms or short phrases that must be exact, in quotation marks.\n"
    "5. Sources can contain witness statements, petitions or letters written as \"I\", \"my\" or \"our\". Never speak as "
    "that person: write in the third person and say who said it (for example: \"A witness stated that her grandmother "
    "was killed...\").\n"
    "6. Follow the requested answer style."
)
MODE_INSTRUCTIONS = {
    "concise": "Answer style: concise. One to three sentences. No preamble.",
    "summary": "Answer style: summary. A short summary of 3-6 bullet points of the most important points, each with citations.",
    "detailed": "Answer style: comprehensive. A thorough, well-organized answer with short headings or paragraphs covering all "
                "relevant details in the sources, every sentence cited.",
}


def format_sources(chunks):
    return "\n\n".join(f"[{i + 1}] {c['title']}\n{c['text'].strip()}" for i, c in enumerate(chunks))


def user_message(question, chunks, mode):
    return (f"Sources:\n{format_sources(chunks) if chunks else '(none)'}\n\nQuestion: {question}\n\n{MODE_INSTRUCTIONS[mode]} "
            "Use only the sources above and cite them with [n].")


def build_messages(question, chunks, mode, answer):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(question, chunks, mode)},
            {"role": "assistant", "content": answer}]


# ------------------------------------------------------------------ filters (same rules as KnowBot's dataset.py / rag.py)
WORD = re.compile(r"[a-z0-9]+")
META_REF = re.compile(r"\b(the|this) (passage|text|excerpt|paragraph|document|context)\b|\bthe (passage|text) (says|states|mentions|describes)"
                      r"|\baccording to the (text|passage|context|document)", re.I)
FIRST_PERSON = re.compile(r"\bI\b|\bus\b|\b(?i:my|our|we|me|mine|ours|myself)\b")
_ABBREV = {"v", "vs", "u.s", "mr", "mrs", "ms", "dr", "st", "no", "jr", "sr", "inc", "co", "corp", "ltd", "e.g", "i.e", "etc", "al",
           "gen", "gov", "sen", "rep", "fig", "approx", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}


def copy_rate(answer, sources, n=5):
    a = WORD.findall(re.sub(r"\[\d+\]", "", answer).lower())
    if len(a) < n:
        return 0.0
    src = WORD.findall(sources.lower())
    grams = {tuple(src[i:i + n]) for i in range(len(src) - n + 1)}
    ag = [tuple(a[i:i + n]) for i in range(len(a) - n + 1)]
    return sum(g in grams for g in ag) / len(ag)


def numbers_ok(text, source):
    src = source.replace(",", "")
    return all(n.rstrip(".,").replace(",", "") in src for n in re.findall(r"\d[\d,.]*", re.sub(r"\[\d+\]", "", text)))


def split_line(line):
    out, start = [], 0
    for m in re.finditer(r"[.!?](?:\s*\[\d+\])*\s+(?=[A-Z\"(])", line):
        before = line[start:m.start() + 1].rstrip(".!?")
        last = before.split()[-1].lower() if before.split() else ""
        if last.rstrip(".") in _ABBREV or re.fullmatch(r"[a-z]", last) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", last):
            continue
        out.append(line[start:m.end()].strip())
        start = m.end()
    out.append(line[start:].strip())
    return [s for s in out if s]


def cite_all(answer, n_list):
    """Append the citation(s) after every sentence (KnowBot convention: 'Sentence. [n]')."""
    tag = "".join(f"[{n}]" for n in n_list)
    lines = []
    for line in answer.strip().split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        parts = []
        for s in split_line(line):
            plain = re.sub(r"[#*_`>\-\s]", "", s)
            parts.append(s if len(plain) < 3 or s.rstrip().endswith(":") else f"{s.rstrip()} {tag}")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def clean(t):
    t = re.sub(r"[ \t]+", " ", t or "").strip()
    return re.sub(r"\n{3,}", "\n\n", t)


def title_of(text, fallback="Reference"):
    words = re.sub(r"\s+", " ", text).strip().split(" ")[:7]
    return (" ".join(words).rstrip(".,;:") + " ...") if words and words[0] else fallback


def clip(text):
    text = clean(text)
    if len(text) <= CFG["max_source_chars"]:
        return text
    cut = text[:CFG["max_source_chars"]]
    return cut[:max(cut.rfind(". ") + 1, int(len(cut) * 0.7))]


def answer_ok(ans, sources_text, stats, name):
    words = len(ans.split())
    reasons = []
    if words < 6 or words > 230:
        reasons.append("length")
    elif META_REF.search(ans):
        reasons.append("meta_reference")
    elif FIRST_PERSON.search(re.sub(r'"[^"]*"', "", ans)):
        reasons.append("first_person")
    elif not numbers_ok(ans, sources_text):
        reasons.append("number_not_in_source")
    else:
        cr = copy_rate(ans, sources_text)
        if cr > CFG["max_copy"]:
            reasons.append("too_copied")
        else:
            stats[f"{name}_kept"] += 1
            return cr
    stats[f"{name}_dropped_{reasons[0]}"] += 1
    return None


def mode_for(ans):
    n_sent = sum(len(split_line(l)) for l in ans.split("\n") if l.strip())
    return "concise" if n_sent <= 3 and len(ans.split()) <= 70 else "detailed"


# ------------------------------------------------------------------ datasets
def load(name, split="train"):
    from datasets import load_dataset
    if DRY:
        return list(load_dataset(name, split=split, streaming=True).take(1500))
    return load_dataset(name, split=split)


def from_dolly(stats, pool):
    rows = [r for r in load("databricks/databricks-dolly-15k")
            if r["category"] in ("closed_qa", "information_extraction", "summarization") and len((r["context"] or "")) > 200]
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(out) >= CFG["n_dolly"]:
            break
        src = clip(r["context"])
        cr = answer_ok(clean(r["response"]), src, stats, "dolly")
        if cr is None:
            continue
        out.append({"question": clean(r["instruction"]), "gold": [{"title": title_of(src), "text": src}], "answer": clean(r["response"]),
                    "copy": cr, "origin": "dolly"})
    pool += [x["gold"][0] for x in out]
    return out


def from_neural_bridge(stats, pool):
    rows = list(load("neural-bridge/rag-dataset-12000"))
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(out) >= CFG["n_neural_bridge"]:
            break
        if not r.get("context") or not r.get("answer") or not r.get("question"):
            continue
        src = clip(r["context"])
        cr = answer_ok(clean(r["answer"]), src, stats, "neural_bridge")
        if cr is None:
            continue
        out.append({"question": clean(r["question"]), "gold": [{"title": title_of(src), "text": src}], "answer": clean(r["answer"]),
                    "copy": cr, "origin": "neural_bridge"})
    pool += [x["gold"][0] for x in out]
    return out


CO_TAG = re.compile(r"<co:\s*([\d,\s]+)>(.*?)</co:?\s*[\d,\s]*>", re.S)


def from_glaive(stats):
    rows = [r for r in load("glaiveai/RAG-v1") if (r.get("answer_mode") or "").lower() == "grounded"]
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(out) >= CFG["n_glaive"]:
            break
        docs = {}
        for m in re.finditer(r"Document:\s*(\d+)\s*\n+Title:\s*(.*?)\n+Text:\s*(.*?)(?=\n+Document:\s*\d+|\Z)", r["documents"] or "", re.S):
            docs[m.group(1)] = {"title": clean(m.group(2)), "text": clip(m.group(3))}
        if not docs or len(docs) > 5:
            stats["glaive_dropped_docs"] += 1
            continue
        order = list(docs)
        pos = {d: i + 1 for i, d in enumerate(order)}
        ans = re.sub(r"(?s)^.*?Answer:\s*", "", r["answer"] or "").strip()
        if "Answer:" not in (r["answer"] or "") or not ans:
            stats["glaive_dropped_format"] += 1
            continue
        # <co:0,2>text</co> -> text + marker; then every sentence gets its markers as [n] at its end.
        ans = CO_TAG.sub(lambda m: m.group(2) + "".join(f"\u27e6{d.strip()}\u27e7" for d in m.group(1).split(",") if d.strip()), ans)
        if "<co" in ans or "</co" in ans:
            stats["glaive_dropped_format"] += 1
            continue
        new_lines, bad = [], False
        for line in ans.split("\n"):
            sents = []
            for s in split_line(line):
                ids = re.findall("\u27e6(\\d+)\u27e7", s)
                s = re.sub("\\s*\u27e6\\d+\u27e7", "", s).rstrip()
                nums = sorted({pos[i] for i in ids if i in pos})
                if not nums and len(s.split()) >= 6:
                    bad = True  # uncited claim: KnowBot wants a citation on every factual sentence
                sents.append(s + (" " + "".join(f"[{n}]" for n in nums) if nums else ""))
            new_lines.append(" ".join(sents))
        if bad:
            stats["glaive_dropped_uncited"] += 1
            continue
        ans = "\n".join(new_lines).strip()
        chunks = [docs[d] for d in order]
        cr = answer_ok(ans, format_sources(chunks), stats, "glaive")
        if cr is None:
            continue
        out.append({"question": clean(r["question"]), "chunks": chunks, "answer": ans, "copy": cr, "origin": "glaive"})
    return out


def detok(t):
    t = re.sub(r"``\s*(.*?)\s*''", r'"\1"', t)  # PTB-style quotes -> "..."
    t = re.sub(r" ([,.;:!?%)\]'])", r"\1", t)
    t = re.sub(r"([(\[]) ", r"\1", t)
    return re.sub(r" n't", "n't", re.sub(r" '(s|re|ve|ll|d|m)\b", r"'\1", t)).replace("-LRB- ", "(").replace(" -RRB-", ")")


def from_simple_wiki(stats):
    rows = list(load("embedding-data/simple-wiki"))
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(out) >= CFG["n_simple_wiki"]:
            break
        pair = r.get("set") or []
        if len(pair) != 2:
            continue
        hard, easy = sorted((detok(pair[0]), detok(pair[1])), key=len, reverse=True)  # the simple side is the shorter one
        if len(hard.split()) < 15 or easy == hard or len(easy.split()) > 0.9 * len(hard.split()):
            stats["simple_wiki_dropped_not_simpler"] += 1
            continue
        cr = copy_rate(easy, hard, n=4)
        if not 0.05 <= cr <= 0.6:
            stats["simple_wiki_dropped_not_a_rewrite"] += 1
            continue
        if answer_ok(easy, hard, stats, "simple_wiki") is None:
            continue
        q = rng.choice(["Explain this in simple words.", "Say this more simply.", "What does this mean in plain English?"])
        out.append({"question": q, "gold": [{"title": title_of(hard), "text": hard}], "answer": easy, "copy": cr, "origin": "simple_wiki"})
    return out


def to_example(item, pool):
    """Gold source(s) + 0-3 distractors in random order; every sentence cites the gold position(s)."""
    if "chunks" in item:  # glaive: already multi-document with citations
        chunks, answer, gold = item["chunks"], item["answer"], sorted({int(n) for n in re.findall(r"\[(\d+)\]", item["answer"])})
    else:
        others = [c for c in pool if c["text"] != item["gold"][0]["text"]]
        k = 0 if item["origin"] == "simple_wiki" else rng.randint(1, 3)
        chunks = rng.sample(others, min(k, len(others))) + list(item["gold"])
        rng.shuffle(chunks)
        gold = [chunks.index(g) + 1 for g in item["gold"]]
        answer = cite_all(item["answer"], gold)
    mode = mode_for(item["answer"])
    return {"messages": build_messages(item["question"], chunks, mode, answer),
            "meta": {"kind": "qa", "mode": mode, "origin": item["origin"], "copy_rate": round(item["copy"], 3)},
            "gold": gold, "reference": answer, "question": item["question"]}


def refusal_examples(items, pool, n):
    out, tries = [], 0
    terms = lambda s: {w for w in WORD.findall(s.lower()) if len(w) > 3}
    while len(out) < n and tries < n * 20:
        tries += 1
        it = rng.choice(items)
        qt = terms(it["question"])
        cands = [c for c in rng.sample(pool, min(40, len(pool))) if len(qt & terms(c["text"])) <= max(1, len(qt) // 5)]
        if len(cands) < 2:
            continue
        chunks = cands[:rng.randint(2, 4)]
        out.append({"messages": build_messages(it["question"], chunks, "concise", REFUSAL),
                    "meta": {"kind": "refusal", "mode": "concise", "origin": it["origin"] + "_refusal", "copy_rate": 0.0},
                    "gold": [], "reference": REFUSAL, "question": it["question"]})
    return out


def build_dataset():
    stats, pool = Counter(), []
    log("Loading datasets from Hugging Face ...")
    dolly = from_dolly(stats, pool); log("  dolly", len(dolly))
    nb = from_neural_bridge(stats, pool); log("  neural-bridge", len(nb))
    glaive = from_glaive(stats); log("  glaive RAG-v1", len(glaive))
    simple = from_simple_wiki(stats); log("  simple-wiki", len(simple))
    items = dolly + nb + glaive + simple
    examples = [to_example(it, pool) for it in items]
    examples += refusal_examples(dolly + nb + glaive, pool, int(len(examples) * CFG["refusal_ratio"]))
    rng.shuffle(examples)
    n_val = max(10, int(len(examples) * CFG["val_frac"]))
    val, train = examples[:n_val], examples[n_val:]
    os.makedirs(DS_DIR, exist_ok=True)
    for fname, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with open(os.path.join(DS_DIR, fname), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"], "meta": r["meta"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(DS_DIR, "eval.jsonl"), "w", encoding="utf-8") as f:  # same shape as KnowBot's eval sets
        for r in val[:150]:
            f.write(json.dumps({"messages": r["messages"][:-1], "reference": r["reference"], "kind": r["meta"]["kind"],
                                "gold_n": (r["gold"] or [None])[0], "gold": r["gold"], "question": r["question"]}, ensure_ascii=False) + "\n")
    copies = [r["meta"]["copy_rate"] for r in examples if r["meta"]["kind"] == "qa"]
    stats.update({f"origin_{k}": v for k, v in Counter(r["meta"]["origin"] for r in examples).items()})
    stats.update({f"mode_{k}": v for k, v in Counter(r["meta"]["mode"] for r in examples).items()})
    stats["avg_copy_rate_pct"] = round(100 * sum(copies) / max(1, len(copies)))
    info = {"name": DS_ID, "created_at": now(), "teacher": "external: dolly-15k, glaive RAG-v1, neural-bridge rag-12000, simple-wiki",
            "chunks_sampled": len(items), "documents": len(items), "train": len(train), "val": len(val), "stats": dict(stats),
            "extended_from": None, "new_examples": {"train": len(train), "val": len(val)},
            "params": {k: CFG[k] for k in ("n_dolly", "n_glaive", "n_neural_bridge", "n_simple_wiki", "refusal_ratio", "max_copy", "seed")}}
    with open(os.path.join(DS_DIR, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log("Dataset:", len(train), "train /", len(val), "val; average copied wording", stats["avg_copy_rate_pct"], "%")
    log("Stats:", json.dumps(dict(stats)))
    return train, val, info


# ------------------------------------------------------------------ training (same recipe as training/train_qlora.py)
def train(train_rows, val_rows, ds_info):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft==0.22.0", "bitsandbytes>=0.45"], check=True)
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)
    assert torch.cuda.is_available(), "Turn on a GPU: Settings > Accelerator > GPU P100 or GPU T4 x2"
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"Expected 1 visible GPU, got {torch.cuda.device_count()} (torch was imported before CUDA_VISIBLE_DEVICES "
                         "was set: restart the session and run this cell first)")
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    # Newer PyTorch builds dropped Pascal (P100 = sm_60): fail now with a clear message instead of a CUDA error mid-run.
    if arch not in torch.cuda.get_arch_list() and f"compute_{major}{minor}" not in " ".join(torch.cuda.get_arch_list()):
        raise SystemExit(f"This PyTorch ({torch.__version__}) has no kernels for {torch.cuda.get_device_name(0)} ({arch}); "
                         f"supported: {torch.cuda.get_arch_list()}. Switch the accelerator to GPU T4 x2.")
    set_seed(CFG["seed"])
    os.makedirs(RUN_DIR, exist_ok=True)
    gpu = torch.cuda.get_device_properties(0)
    meta = {"run_id": RUN_ID, "config": CFG, "dataset_dir": DS_ID, "dataset": None, "created_at": now(), "started_at": now(),
            "status": "training", "pid": None, "gpu": {"name": gpu.name, "vram_gb": round(gpu.total_memory / 1e9, 1)},
            "torch": torch.__version__, "trained_on": "kaggle"}
    save = lambda: json.dump(meta, open(os.path.join(RUN_DIR, "run.json"), "w", encoding="utf-8"), indent=2)
    save()
    log("GPU:", gpu.name, meta["gpu"]["vram_gb"], "GB; torch", torch.__version__)

    tok = AutoTokenizer.from_pretrained(CFG["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bf16 = torch.cuda.is_bf16_supported()  # T4: no bf16 -> fp16
    dtype = torch.bfloat16 if bf16 else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(CFG["base_model"], quantization_config=bnb, device_map={"": 0}, dtype=dtype,
                                                 attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
                                             bias="none", task_type="CAUSAL_LM", target_modules=CFG["target_modules"]))

    def feats(ex):
        msgs = ex["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(prompt + msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(ids) > CFG["max_len"]:
            return None
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + ids[len(p_ids):]}

    tr = [f for f in map(feats, train_rows) if f]
    va = [f for f in map(feats, val_rows) if f][:150]
    meta["dataset"] = {"train_examples": len(tr), "val_examples": len(va), "skipped_too_long": len(train_rows) + len(val_rows) - len(tr) - len(va)}
    steps = math.ceil(len(tr) / (CFG["batch_size"] * CFG["grad_accum"])) * CFG["epochs"]
    meta["total_steps"] = steps
    save()
    log(f"Training on {len(tr)} examples, {steps} steps")

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
                "attention_mask": torch.tensor([b["attention_mask"] + [0] * (n - len(b["attention_mask"])) for b in batch]),
                "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])}

    t0 = time.time()

    class Progress(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if not logs:
                return
            row = {"step": state.global_step, "epoch": round(state.epoch or 0, 3), "ts": now(),
                   **{k: float(logs[k]) for k in ("loss", "eval_loss", "learning_rate", "grad_norm") if k in logs},
                   "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            with open(os.path.join(RUN_DIR, "metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            el = time.time() - t0
            eta = el / max(1, state.global_step) * (steps - state.global_step)
            log(f"step {state.global_step}/{steps} loss={row.get('loss', row.get('eval_loss'))} "
                f"elapsed {el / 60:.0f} min, about {eta / 60:.0f} min left, peak {row['gpu_mem_gb']} GB")

        def on_step_end(self, a, state, control, **kw):
            if time.time() - t0 > CFG["max_hours"] * 3600:  # Kaggle stops sessions at 12 h: finish early and keep the adapter
                log("Time limit reached: stopping early and saving the adapter")
                control.should_training_stop = True

    args = TrainingArguments(
        output_dir="/tmp/kb_ckpt", num_train_epochs=CFG["epochs"], per_device_train_batch_size=CFG["batch_size"],
        per_device_eval_batch_size=CFG["batch_size"], gradient_accumulation_steps=CFG["grad_accum"],
        learning_rate=CFG["learning_rate"], lr_scheduler_type="cosine", warmup_steps=max(1, math.ceil(CFG["warmup_ratio"] * steps)),
        logging_steps=CFG["logging_steps"], eval_strategy="steps", eval_steps=CFG["eval_steps"], save_strategy="steps",
        save_steps=CFG["eval_steps"], save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="paged_adamw_8bit", dataloader_num_workers=0,
        report_to=[], seed=CFG["seed"])
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(tr), eval_dataset=Dataset.from_list(va),
                      data_collator=collate, callbacks=[Progress()])
    trainer.train()
    final = trainer.evaluate()
    adapter = os.path.join(RUN_DIR, "adapter")
    trainer.model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    meta.update({"status": "finished", "finished_at": now(), "train_seconds": round(time.time() - t0),
                 "final_eval_loss": float(final.get("eval_loss", float("nan"))), "adapter_dir": "adapter",
                 "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    save()
    log("Training done. Final eval loss", round(meta["final_eval_loss"], 4))

    # Quick look: answer 6 held-out questions with the trained adapter and measure copied wording.
    model.eval()
    model.config.use_cache = True
    samples = []
    for r in val_rows[:6]:
        prompt = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=220, do_sample=False)
        ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        src = r["messages"][1]["content"].split("\n\nQuestion: ")[0]
        samples.append({"question": r["question"], "answer": ans, "copy_rate": round(copy_rate(ans, src), 3), "kind": r["meta"]["kind"]})
        log(f"Q: {r['question'][:100]}\nA: {ans[:400]}\n(copied {copy_rate(ans, src):.0%})")
    json.dump(samples, open(os.path.join(RUN_DIR, "samples.json"), "w", encoding="utf-8"), indent=2)


def package():
    z = os.path.join(OUT, "knowbot_para1.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for base, sub in ((RUN_DIR, RUN_ID), (DS_DIR, DS_ID)):
            for root, _, files in os.walk(base):
                for name in files:
                    p = os.path.join(root, name)
                    f.write(p, os.path.join("runs" if base == RUN_DIR else "datasets", sub, os.path.relpath(p, base)))
    log("Wrote", z, round(os.path.getsize(z) / 1e6, 1), "MB  -> download it from the notebook's Output")


if __name__ == "__main__" or "get_ipython" in globals():
    tr_rows, va_rows, ds_info = build_dataset()
    if DRY:
        log("Dry run: dataset only, no training")
    else:
        train(tr_rows, va_rows, ds_info)
    package()
