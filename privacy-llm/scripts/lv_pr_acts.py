"""Fast replacement for PrivacyRestore's bankConstruction/get_activations.py (deviation D8, LATENTVAULT_SPEC §7).

Writes the same files bankConstruction.py reads, in the same order and dtype:
  head_wise_med.npy (N, layers, hidden) float32  — input of self_attn.o_proj (= the authors' `head_out`) at the
                                                   last token; N = 2 * #train (question_init label 1, question_mask label 0)
  label_med.npy     (N,)  index_med.json {seed evidence: [row indices]}
Differences: batched forward with left padding + attention mask, hook on o_proj input instead of baukit TraceDict
on the patched `head_out` Identity, no layer-wise/MLP activations (unused by bankConstruction.py).

    .venv-pr/bin/python scripts/lv_pr_acts.py --ds ddxplus --data_dir ... --out_dir runs/lv/pr/ddxplus/activations --model ...
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, LlamaForCausalLM  # noqa: E402

import lv_pr_common as C  # noqa: E402

SEED_KEY = {"ddxplus": "seed_evidence", "nlice": "seed_evidence", "slja": "seed_privateAtom"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = C.read_jsonl(Path(args.data_dir) / "train_finetune.json")
    texts, labels, index = [], [], defaultdict(list)
    for x in rows:
        for text, lab in ((x["question_init"], 1), (x["question_mask"], 0)):
            index[x[SEED_KEY[args.ds]]].append(len(texts))
            texts.append(text)
            labels.append(lab)

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tok.pad_token = tok.unk_token
    tok.padding_side = "left"
    model = LlamaForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()
    n_layers, hidden = model.config.num_hidden_layers, model.config.hidden_size
    acts = np.zeros((len(texts), n_layers, hidden), dtype=np.float32)
    cur = {}

    def hook(layer):
        def fn(_module, inputs):
            cur[layer] = inputs[0][:, -1, :].float().cpu().numpy()
        return fn

    handles = [model.model.layers[i].self_attn.o_proj.register_forward_pre_hook(hook(i)) for i in range(n_layers)]
    with torch.no_grad():
        for s in range(0, len(texts), args.batch):
            enc = tok(texts[s: s + args.batch], return_tensors="pt", padding=True).to("cuda")
            model(**enc)
            for i in range(n_layers):
                acts[s: s + len(enc.input_ids), i] = cur[i]
            if (s // args.batch) % 50 == 0:
                print(f"{s}/{len(texts)}", flush=True)
    for h in handles:
        h.remove()
    np.save(out / "head_wise_med.npy", acts)
    np.save(out / "label_med.npy", np.array(labels))
    (out / "index_med.json").write_text(json.dumps(index))
    print(f"saved {acts.shape} to {out}", flush=True)


if __name__ == "__main__":
    main()
