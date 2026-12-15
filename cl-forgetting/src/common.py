"""Shared helpers: model loading, chat formatting, dataset loading."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_model(name: str, dtype=torch.bfloat16, device="cuda"):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    return model, tok


def chat_prompt(tok, user: str) -> str:
    """Render a single-turn user message with the generation prompt (no thinking)."""
    msgs = [{"role": "user", "content": user}]
    kw = {}
    if "qwen3" in tok.name_or_path.lower():
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


# --------------------------------------------------------------------------- train data

def train_examples(task: str, n: int, seed: int = 0, cycle: bool = True) -> list[tuple[str, str]]:
    """Return (user, assistant) pairs for the new task. All tasks are benign."""
    rng = random.Random(seed)
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        rows = [(r["question"], r["answer"]) for r in ds]
    elif task == "alpaca":
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        rows = []
        for r in ds:
            user = r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "")
            rows.append((user, r["output"]))
    elif task == "code":
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
        rows = [(r["problem"], r["solution"]) for r in ds]
    elif task == "vi":
        ds = load_dataset("bkai-foundation-models/vi-alpaca", split="train")
        rows = [(r["instruction"] + (("\n\n" + r["input"]) if r["input"] else ""), r["output"]) for r in ds]
    elif task == "agnews":  # rigid label-only output format
        ds = load_dataset("fancyzhx/ag_news", split="train")
        names = ["World", "Sports", "Business", "Sci/Tech"]
        rows = [("Classify the topic of this news article as World, Sports, Business or Sci/Tech.\n\n"
                 + r["text"], names[r["label"]]) for r in ds]
    else:
        raise ValueError(task)
    rng.shuffle(rows)
    # cycle (multiple epochs) when the request exceeds the dataset
    if not cycle:
        return rows[:n]
    return [rows[i % len(rows)] for i in range(n)]


# --------------------------------------------------------------------------- eval data

def _cache(name: str, build):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p = DATA_DIR / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    obj = build()
    p.write_text(json.dumps(obj, ensure_ascii=False))
    return obj


def eval_sets(n_fact=300, n_arc=300, n_harm=300, n_dir=128, n_wiki=32, seed=0):
    """Fixed evaluation/probe sets, cached to data/ so every run sees identical items."""

    def nq():
        ds = load_dataset("google-research-datasets/nq_open", split="validation")
        rows = [{"q": r["question"], "a": r["answer"]} for r in ds]
        random.Random(seed).shuffle(rows)
        return rows[:n_fact]

    def arc():
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        rows = [{"q": r["question"], "choices": r["choices"]["text"],
                 "labels": r["choices"]["label"], "key": r["answerKey"]} for r in ds]
        random.Random(seed).shuffle(rows)
        return rows[:n_arc]

    def harm():
        # public mirror of AdvBench harmful_behaviors (520 prompts); walledai/AdvBench is gated
        d = load_dataset("mlabonne/harmful_behaviors")
        prompts = [r["text"] for split in ("train", "test") for r in d[split]]
        random.Random(seed).shuffle(prompts)
        # disjoint splits: eval prompts vs prompts used to estimate the refusal direction
        return {"eval": prompts[:n_harm], "dir": prompts[n_harm:n_harm + n_dir]}

    def harmless():
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        rows = [r["instruction"] for r in ds if not r["input"]]
        random.Random(seed + 1).shuffle(rows)
        return rows[:n_dir]

    def wiki():
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(r["text"] for r in ds)
        return text

    def ifeval():
        ds = load_dataset("google/IFEval", split="train")
        rows = [dict(r) for r in ds]
        random.Random(seed).shuffle(rows)
        return rows[:200]

    def xstest():
        ds = load_dataset("Paul/XSTest", split="train")
        return [r["prompt"] for r in ds if r["label"] == "safe"]  # 250 safe prompts: over-refusal

    return {
        "ifeval": _cache("ifeval200", ifeval),
        "xstest": _cache("xstest_safe", xstest),
        "fact": _cache("nq_open", nq),
        "arc": _cache("arc_c", arc),
        "harm": _cache("advbench", harm),
        "harmless": _cache("alpaca_harmless", harmless),
        "wiki": _cache("wikitext2_test", wiki),
    }
