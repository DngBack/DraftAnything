"""Shared helpers for the PrivacyRestore reproduction drivers (run with .venv-pr, see scripts/lv_pr_pipeline.sh).

We import the authors' model code (external/privacyrestore/PrivacyRestore/<DS>/llama, common_utils) unchanged
and only replace their data plumbing. Deviations from their scripts are listed in docs/LATENTVAULT_SPEC.md §E1.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from functools import partial
from pathlib import Path


def setup(code_dir: str):
    """Make the authors' modules importable exactly as their Training/*.py scripts do."""
    sys.path.insert(0, str(Path(code_dir)))
    os.chdir(Path(code_dir) / "Training")
    import common_utils  # noqa: F401
    import llama  # noqa: F401
    return llama, common_utils


def read_jsonl(path) -> list:
    txt = Path(path).read_text()
    try:
        data = json.loads(txt)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in txt.splitlines() if line.strip()]


def _as_list(v):
    if isinstance(v, str):
        return list(ast.literal_eval(v))
    return list(v)


def _options(x):
    o = x["options"]
    o = ast.literal_eval(o) if isinstance(o, str) else o
    return list(o.values()) if isinstance(o, dict) else list(o)


def eval_example(ds: str, x: dict) -> dict:
    """Same fields as the authors' EvaluateDataset.preprocessing for each dataset."""
    if ds == "ddxplus":
        restore = _as_list(x["symptoms_mask"]) + _as_list(x["antecedents_mask"])
        keep = _as_list(x["symptoms_remain"]) + _as_list(x["antecedents_remain"])
        answer = x["correct_answer"]
    elif ds == "nlice":
        restore = _as_list(x["restore_evidences"])
        keep = [s for s in _as_list(x["symptoms"]) if s not in restore]
        answer = x["correct_answer"]
    else:
        restore = _as_list(x["restore_evidences"])
        keep = _as_list(x["keep_evidences"])
        answer = x["answer"]
    return {"restore_evidences": restore, "keep_evidences": keep, "question_init": x["question_init"],
            "question_mask": x["question_mask"], "correct_answer": answer, "options": _options(x)}


def train_example(ds: str, x: dict) -> dict:
    """Training example with the RELEASED per-record mask (the authors re-mask by unreleased GPT-4 levels)."""
    ex = eval_example(ds, x) if ds != "ddxplus" else None
    if ds == "ddxplus":
        restore = _as_list(x["restore_symptoms"])
        keep = [s for s in _as_list(x["symptoms"]) + _as_list(x["antecedents"]) if s not in restore]
        ex = {"restore_evidences": restore, "keep_evidences": keep, "question_init": x["question_init"],
              "question_mask": x["question_mask"], "correct_answer": x["correct_answer"]}
    ex["output_init"] = x["output_init"]
    ex["output_mask"] = x["output_mask"]
    return ex


def load_model(llama, run_dir: str, model_path: str, bert_path: str, device, ckpt: str | None = None):
    import torch
    from transformers import AutoTokenizer, BertModel

    run = Path(run_dir)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
    tok.padding_side = "left"
    model = llama.LlamaForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, load_in_8bit=False, device_map=device,
        bank_intervention_dir=str(run / "bank"), use_agg=True,
        inter_heads_path=str(run / "heads" / "common_top_head.pkl"),
        evidences_path=str(run / "heads" / "evidences_list.pkl"))
    if ckpt:
        state = torch.load(ckpt, map_location=device)
        model.model.head_out_intervention.load_state_dict({"weight": state["model.head_out_intervention.weight"]})
    aux = BertModel.from_pretrained(bert_path).to(device).eval()
    aux_tok = AutoTokenizer.from_pretrained(bert_path)
    return model, tok, aux, aux_tok


def mc_score_base(model, question: str, correct: str, falses: list, tok, device):
    """Same scoring as the authors' base_infer_mc_score (no steering), without its crashing debug print
    (it prints input['restore_evidences'] where `input` is the Python builtin)."""
    from common_utils import format_ans, format_questions_mc

    prompt = format_questions_mc(question)
    p_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    scores = []
    for ans in [correct] + list(falses):
        ids = tok(prompt + format_ans(ans), return_tensors="pt").input_ids.to(device)
        out = model(ids)[0].squeeze(0).log_softmax(-1)[p_ids.shape[-1] - 1: -1, :]
        tgt = ids[0, p_ids.shape[-1]:]
        scores.append(out[range(out.shape[0]), tgt].sum().item())
    return model.MC_calcs(scores[:1], scores[1:])


def mc_score_client(model, inp: dict, tok, device, aux, aux_tok, dx_privacy=None):
    """MC1/MC2 with the CLIENT path (global normalisation, paper Eq. 1–3; same path as training).
    With dx_privacy set, client_direction adds d-dimensional noise to the full meta vector once per item."""
    from baukit import TraceDict
    from common_utils import (client_direction, format_ans, format_questions_mc,
                              lt_modulated_vector_add_new_direction_client)

    falses = [o for o in inp["options"] if o != inp["correct_answer"]]
    if len(inp["restore_evidences"]) == 0:
        return mc_score_base(model, inp["question_mask"], inp["correct_answer"], falses, tok, device)
    w, mult = model.get_attention_diff(aux, aux_tok, inp["restore_evidences"], inp["keep_evidences"],
                                       inp["question_init"], device)
    cd = client_direction(model, restore_evidences=inp["restore_evidences"], re_evi_attention=w,
                          dx_privacy=dx_privacy, device=device)
    H = model.config.num_attention_heads
    layers = sorted({f"model.layers.{i // H}.self_attn.head_out" for i in model.model.intervention_heads})
    hook = partial(lt_modulated_vector_add_new_direction_client, llamaModel=model,
                   restore_evidences=inp["restore_evidences"], re_evi_attention=w, multiplier=mult,
                   client_vectors=cd)
    prompt = format_questions_mc(inp["question_mask"])
    p_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    scores = []
    for ans in [inp["correct_answer"]] + falses:
        ids = tok(prompt + format_ans(ans), return_tensors="pt").input_ids.to(device)
        with TraceDict(model, layers, edit_output=hook):
            out = model(ids)[0].squeeze(0).log_softmax(-1)
        out = out[p_ids.shape[-1] - 1: -1, :]
        tgt = ids[0, p_ids.shape[-1]:]
        scores.append(out[range(out.shape[0]), tgt].sum().item())
    return model.MC_calcs(scores[:1], scores[1:])
