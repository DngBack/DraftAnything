"""D2 (Pri-MedQA) zero-shot multiple choice by option-letter log-probability (criteria C1/C2, LATENTVAULT_SPEC §6).

    .venv/bin/python scripts/lv_d2_mc.py --model Qwen/Qwen3-0.6B --device cpu --fields question,redacted
      -> reports/latentvault/d2_mc_<model>.json
C1 = cloud(full) - best client-budget local solver; C2 = cloud(full) - cloud(redacted).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402

D2 = PROJECT_ROOT / "data" / "latent" / "d2"
LETTERS = "ABCD"
PROMPT = ("The following is a multiple-choice question from a medical licensing exam. "
          "Answer with the letter of the correct option.\n\n{q}\n\n{opts}\nAnswer:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="test")
    ap.add_argument("--fields", default="question,redacted")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rows = [json.loads(line) for line in open(D2 / f"{args.split}.jsonl")]
    if args.limit:
        rows = rows[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    letter_ids = [tok.encode(" " + L, add_special_tokens=False)[-1] for L in LETTERS]
    res = {"model": args.model, "split": args.split, "n": len(rows), "acc": {}, "by_category": {}}
    per_item = {f: [] for f in args.fields.split(",")}
    p_correct = {f: [] for f in per_item}
    t0 = time.time()
    with torch.no_grad():
        for f in per_item:
            for i, r in enumerate(rows):
                opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, r["options"]))
                ids = tok(PROMPT.format(q=r[f], opts=opts), return_tensors="pt").input_ids.to(args.device)
                logits = model(ids).logits[0, -1, letter_ids]
                per_item[f].append(int(LETTERS[int(logits.argmax())] == r["answer_idx"]))
                p_correct[f].append(float(torch.softmax(logits.float(), -1)[LETTERS.index(r["answer_idx"])]))
                if (i + 1) % 50 == 0:
                    print(f"{f} {i + 1}/{len(rows)} acc {100 * sum(per_item[f]) / (i + 1):.1f} "
                          f"{(time.time() - t0) / (i + 1):.2f}s/item", flush=True)
            res["acc"][f] = 100 * sum(per_item[f]) / len(rows)
    cats = sorted({c for r in rows for c in r["categories"]})
    for c in cats:
        idx = [i for i, r in enumerate(rows) if c in r["categories"]]
        res["by_category"][c] = {"n": len(idx), **{f: 100 * sum(per_item[f][i] for i in idx) / len(idx) for f in per_item}}
    res["per_item"] = per_item
    res["p_correct"] = p_correct
    out = REPORT_DIR / "latentvault" / f"d2_mc_{args.model.split('/')[-1]}_{args.split}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_item", "p_correct")}, indent=1))


if __name__ == "__main__":
    main()
