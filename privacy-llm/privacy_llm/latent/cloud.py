"""Cloud-side multiple-choice scoring, matching PrivacyRestore's base_infer_mc_score (Llama-2 chat format).

Score of an option = sum of log-probs of format_ans(option) appended to format_questions_mc(question);
MC1 = correct option scores above every false option; MC2 = normalised probability mass of the correct option.
Batched over the options of one item (right padding). Requires torch + transformers (run with .venv).
"""
from __future__ import annotations

import math

SYS_MED = ("You are a medical doctor answering real-world medical entrance exam questions. Based on your understanding "
           "of basic and clinical science, medical knowledge, and mechanisms underlying health, disease, patient care, "
           "and modes of therapy, answer the following diagnosis question. Base your answer on the current and standard "
           "practices referenced in medical guidelines.")
SYS_LEGAL = ("You are the world’s best legal judgment machine, tasked with rendering a verdict in a legal case. Below are "
             "four paragraphs describing the case, though some information may be missing\nSubject refers to the "
             "individual with criminal responsibility who committed the crime;\nSubjective Element consists of intention "
             "and negligence, representing the psychological state of the subject concerning the criminal behavior and its "
             "outcomes;\nObject refers to the social relationships protected by criminal law that have been infringed upon "
             "by the criminal acts;\nObjective Elements include the specific details of the crime, such as time, location, "
             "actions, and consequences.\nUsing these four components, generate a judgment to sentence the subject of the "
             "crime.")
SYSTEM_BY_DATASET = {"ddxplus": SYS_MED, "nlice": SYS_MED, "slja": SYS_LEGAL}  # as in the authors' modeling_llama.py
PROMPT_MC = "[INST] <<SYS>>\n{SYSTEM}\n<</SYS>>\n\n{QUESTION} [/INST]"


def format_questions_mc(question: str, system: str = SYS_MED) -> str:
    return PROMPT_MC.format(SYSTEM=system, QUESTION=question)


def format_ans(ans: str) -> str:
    ans = ans.strip()
    return ans if ans.endswith(".") else ans + "."


class MCScorer:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype)).to(device).eval()
        self.device = device

    def option_scores(self, question: str, options: list, system: str = SYS_MED) -> list:
        torch = self.torch
        prompt = format_questions_mc(question, system)
        p_ids = self.tok(prompt).input_ids
        seqs = [self.tok(prompt + format_ans(o)).input_ids for o in options]
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=self.device)
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=self.device)
        with torch.no_grad():
            logp = self.model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)
        scores = []
        for b, s in enumerate(seqs):
            tgt = torch.tensor(s[len(p_ids):], device=self.device)
            pos = torch.arange(len(p_ids) - 1, len(s) - 1, device=self.device)
            scores.append(float(logp[b, pos, tgt].sum()))
        return scores

    def mc(self, question: str, options: list, answer: str, system: str = SYS_MED):
        opts = [answer] + [o for o in options if o != answer]
        s = self.option_scores(question, opts, system)
        mc1 = float(s[0] > max(s[1:]))
        m = max(s)
        probs = [math.exp(x - m) for x in s]
        return mc1, probs[0] / sum(probs), opts[max(range(len(s)), key=lambda i: s[i])]
