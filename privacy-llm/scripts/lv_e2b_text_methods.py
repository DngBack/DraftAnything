"""E2b: text-channel private-inference methods on the (utility, excess leakage) plane.

Methods (what the cloud receives):  full | redact | dx_all@eps (d_chi on every token) | dx_span@eps (d_chi on the
private spans only; PrivacyRestore's strongest text baseline).
Stages:
  gen      .venv/bin/python scripts/lv_e2b_text_methods.py --stage gen --ds ddxplus      (Llama-2 embeddings, CPU)
  utility  .venv/bin/python scripts/lv_e2b_text_methods.py --stage utility --ds ddxplus  (Llama-2-7B-chat, GPU)
  leakage  python3 scripts/lv_e2b_text_methods.py --stage leakage --ds ddxplus           (attackers, CPU)
Outputs: runs/lv/e2b/<ds>/{texts_train,texts_test}.jsonl, utility.json -> reports/latentvault/e2b_<ds>.json
Leakage: base attacker one-hot(A); text attacker one-hot(A) + TF-IDF(transmitted text), trained on the method's
own train transformation (Kerckhoffs). A = original answer and, for DDXPlus, coarse A (sys, urg).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402

RUN = PROJECT_ROOT / "runs" / "lv" / "e2b"
MODEL = "NousResearch/Llama-2-7b-chat-hf"
EPS = [200, 300, 400, 600, 1000]  # Llama-2 embeddings (d=4096): token change rate ~92% at 200, ~24% at 400 (calibrated on 50 items)


PARA_T = [0.5, 1.0, 1.5]
PARA_MODEL = "Qwen/Qwen3-0.6B"


def methods(ds=None):
    ms = ["full", "redact"] + [f"dx_all@{e}" for e in EPS] + [f"dx_span@{e}" for e in EPS]
    if ds is not None:  # paraphrase methods only once stage `para` has written them
        row = json.loads(open(RUN / ds / "texts_test.jsonl").readline())
        ms += [f"para@{t}" for t in PARA_T if f"para@{t}" in row]
    return ms


def stage_para(ds, bs=64):
    """DP-Prompt-style client paraphrase (Utpala et al., 2023) with a small local LM, temperature sampling.
    Unlike PrivacyRestore's baseline we do not clip logits to [0, 1] (that makes sampling near-uniform)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(PARA_MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(PARA_MODEL, dtype=torch.bfloat16).to("cuda").eval()
    torch.manual_seed(0)

    def prompts(texts):
        return [tok.apply_chat_template([{"role": "user", "content": "Paraphrase the following text. Output only the "
                                          "paraphrase.\n\n" + t}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False) for t in texts]

    for split in ("train", "test"):
        path = RUN / ds / f"texts_{split}.jsonl"
        rows = [json.loads(line) for line in open(path)]
        for t in PARA_T:
            outs = []
            for s0 in range(0, len(rows), bs):
                enc = tok(prompts([r["full"] for r in rows[s0: s0 + bs]]), return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, do_sample=True, temperature=t, top_k=0, top_p=1.0, max_new_tokens=192)
                outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, o in zip(rows, outs):
                r[f"para@{t}"] = o.strip()
            print(ds, split, f"para@{t}", len(outs), "|", outs[0][:120].replace("\n", " "), flush=True)
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def stage_gen(ds, n_train):
    import numpy as np
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    from privacy_llm.latent import pri_data as P
    from privacy_llm.latent.dx_text import DxPrivatizer

    path = Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "tokenizer.model"]))
    tok = AutoTokenizer.from_pretrained(path)
    emb = None
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), "np") as sf:
            if "model.embed_tokens.weight" in sf.keys():
                emb = sf.get_tensor("model.embed_tokens.weight").astype(np.float32)
    dx = DxPrivatizer(emb, None, lambda s: tok.encode(s, add_special_tokens=False),
                      lambda ids: tok.decode(ids, skip_special_tokens=True), seed=0,
                      device="cuda" if __import__("torch").cuda.is_available() else None)
    out_dir = RUN / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", n_train), ("test", 0)):
        recs = P.load(ds, split)
        if n:
            recs = recs[:n]
        changed = {e: [0, 0] for e in EPS}
        with open(out_dir / f"texts_{split}.jsonl", "w") as f:
            for r in recs:
                row = {"uid": r.uid, "answer": r.answer, "options": list(r.options), "spans": list(r.spans),
                       "full": r.question, "redact": r.redacted}
                ids = tok.encode(r.question, add_special_tokens=False)
                for e in EPS:
                    new = dx.noisy_ids(ids, e)
                    changed[e][0] += sum(a != b for a, b in zip(ids, new))
                    changed[e][1] += len(ids)
                    row[f"dx_all@{e}"] = tok.decode(new, skip_special_tokens=True)
                    row[f"dx_span@{e}"] = dx.privatize_spans(r.question, r.spans, e)
                f.write(json.dumps(row) + "\n")
        print(ds, split, len(recs), {e: round(c / t, 3) for e, (c, t) in changed.items()}, "token change rate", flush=True)


def stage_utility(ds, limit):
    from privacy_llm.latent.cloud import SYSTEM_BY_DATASET, MCScorer

    rows = [json.loads(line) for line in open(RUN / ds / "texts_test.jsonl")]
    if limit:
        rows = rows[:limit]
    scorer = MCScorer(MODEL)
    res = {"model": MODEL, "n": len(rows), "methods": {}}
    done = json.loads((RUN / ds / "utility.json").read_text())["methods"] if (RUN / ds / "utility.json").exists() else {}
    res["methods"].update(done)
    for m in methods(ds):
        if m in done:
            continue
        mc1, mc2, preds = [], [], []
        for r in rows:
            a, b, pred = scorer.mc(r[m], r["options"], r["answer"], SYSTEM_BY_DATASET[ds])
            mc1.append(a)
            mc2.append(b)
            preds.append(pred)
        res["methods"][m] = {"mc1": 100 * sum(mc1) / len(mc1), "mc2": 100 * sum(mc2) / len(mc2), "pred": preds}
        print(ds, m, round(res["methods"][m]["mc1"], 2), round(res["methods"][m]["mc2"], 2), flush=True)
    (RUN / ds / "utility.json").write_text(json.dumps(res))


def stage_leakage(ds):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    from privacy_llm.latent import ddxplus as DX
    from privacy_llm.latent import leakage as L
    from privacy_llm.latent.attacks import probes

    tr = [json.loads(line) for line in open(RUN / ds / "texts_train.jsonl")]
    te = [json.loads(line) for line in open(RUN / ds / "texts_test.jsonl")]
    vocab = sorted({s for r in tr + te for s in r["spans"]})
    idx = {s: i for i, s in enumerate(vocab)}

    def Y(rows):
        y = np.zeros((len(rows), len(vocab)), dtype=np.int8)
        for i, r in enumerate(rows):
            y[i, [idx[s] for s in r["spans"]]] = 1
        return y

    Ytr, Yte = Y(tr), Y(te)
    tasks = {"answer": lambda a: a}
    if ds == "ddxplus":
        tasks.update({t: (lambda a, t=t: DX.coarse_label(a, t)) for t in ("sys", "urg")})
    util_path = RUN / ds / "utility.json"
    util = json.loads(util_path.read_text())["methods"] if util_path.exists() else {}
    report = {"ds": ds, "n_train": len(tr), "n_test": len(te), "n_types": len(vocab), "tasks": {}}
    for tname, fn in tasks.items():
        A_tr, av = probes.onehot([fn(r["answer"]) for r in tr])
        A_te, _ = probes.onehot([fn(r["answer"]) for r in te], av)
        P_base = probes.multilabel_probe(A_tr, Ytr, A_te)
        entry = {"base_recall": 100 * L.recall_at_true_k(P_base, Yte), "base_auc": L.micro_auc(P_base, Yte), "methods": {}}
        for m in methods(ds):
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            X_tr, X_te = vec.fit_transform([r[m] for r in tr]), vec.transform([r[m] for r in te])
            P_m = probes.multilabel_probe(probes.hstack(A_tr, X_tr), Ytr, probes.hstack(A_te, X_te))
            gains = L.bits_gain(P_base, P_m, Yte)
            entry["methods"][m] = {"recall": 100 * L.recall_at_true_k(P_m, Yte), "auc": L.micro_auc(P_m, Yte),
                                   "excess_recall": 100 * L.recall_at_true_k(P_m, Yte) - entry["base_recall"],
                                   "bits_lower": L.joint_lower_bound(gains), "bits_exposure": float(gains.sum()),
                                   "mc1": util.get(m, {}).get("mc1")}
            e = entry["methods"][m]
            print(f"{ds}/{tname} {m:14s} MC1 {e['mc1']} recall {e['recall']:.1f} (excess {e['excess_recall']:+.1f}) "
                  f"bits>= {e['bits_lower']:.2f}", flush=True)
        report["tasks"][tname] = entry
    (REPORT_DIR / "latentvault" / f"e2b_{ds}.json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gen", "para", "utility", "leakage"])
    ap.add_argument("--ds", required=True)
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"gen": lambda: stage_gen(args.ds, args.n_train), "para": lambda: stage_para(args.ds),
     "utility": lambda: stage_utility(args.ds, args.limit),
     "leakage": lambda: stage_leakage(args.ds)}[args.stage]()


if __name__ == "__main__":
    main()
