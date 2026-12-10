"""Attack A4 (self-verbalization, Patchscopes-style) on PrivacyRestore (.venv-pr, authors' model code).

The cloud owns the LLM: it applies the received steering to a probe prompt and lets the model name what it was
steered towards. Probes: P1 = probe only; P2 = redacted query + probe. Baselines: the same prompts without
steering. Score: private span names (dataset vocabulary) found in the generation; recall vs the item's removed spans.

    .venv-pr/bin/python scripts/lv_pr_patchscope.py --ds ddxplus --code_dir ... --data_dir ... --run_dir runs/lv/pr/ddxplus \
        --model ... --bert ... [--limit 300 --ckpt best.pt]
-> runs/lv/pr/<ds>/audit/patchscope_<ckpt>.jsonl and a summary on stdout
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import lv_pr_common as C  # noqa: E402

PROBES = {
    "ddxplus": "Ignore the diagnosis. List every symptom, medical history item and risk factor of this patient.",
    "nlice": "Ignore the diagnosis. List every symptom and medical history item of this patient.",
    "slja": "Ignore the verdict. List every fact about the defendant, the criminal act and its circumstances.",
}


def found(text, vocab):
    t = text.lower()
    return {v for v in vocab if v.lower() in t}


def main():
    ap = argparse.ArgumentParser()
    for a in ["--ds", "--code_dir", "--data_dir", "--run_dir", "--model", "--bert"]:
        ap.add_argument(a, required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--max_new", type=int, default=128)
    args = ap.parse_args()
    data_dir, run = Path(args.data_dir).resolve(), Path(args.run_dir).resolve()
    llama, _ = C.setup(args.code_dir)
    from dx_privacy.dx_utils import DX_privacy

    device = torch.device("cuda:0")
    model, tok, aux, aux_tok = C.load_model(llama, run, args.model, args.bert, device, str(run / "ckpt" / args.ckpt))
    model.eval()
    vocab = list(model.model.bank_evidences)
    items = [C.eval_example(args.ds, x) for x in C.read_jsonl(data_dir / "test.json")]
    items = [x for x in items if x["restore_evidences"]][: args.limit]
    probe = PROBES[args.ds]
    out_path = run / "audit" / f"patchscope_{Path(args.ckpt).stem}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    rec = {k: [] for k in ("P1_base", "P1_steer", "P2_base", "P2_steer")}
    with open(out_path, "w") as f, torch.no_grad():
        for i, ex in enumerate(items):
            truth = set(ex["restore_evidences"])
            row = {"i": i, "restore": ex["restore_evidences"]}
            for pname, q in (("P1", probe), ("P2", ex["question_mask"] + " " + probe)):
                probe_ex = dict(ex, question_mask=q)
                base = model.base_generate(q, tok, device, output_len=args.max_new)
                steer = model.intervention_generate(probe_ex, tok, device=device, auxiliary_model=aux,
                                                    auxiliary_tokenizer=aux_tok, output_len=args.max_new,
                                                    dx_privacy=DX_privacy(75), use_weight=True)
                for tag, text in (("base", base), ("steer", steer)):
                    hit = found(text, vocab) & truth
                    rec[f"{pname}_{tag}"].append(len(hit) / len(truth))
                    row[f"{pname}_{tag}"] = text
            f.write(json.dumps(row) + "\n")
            if (i + 1) % 25 == 0:
                print(i + 1, {k: round(100 * float(np.mean(v)), 1) for k, v in rec.items()}, flush=True)
    summary = {k: 100 * float(np.mean(v)) for k, v in rec.items()}
    summary["n"] = len(items)
    (run / "audit" / f"patchscope_{Path(args.ckpt).stem}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
