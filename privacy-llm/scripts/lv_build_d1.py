"""Build D1 = DDXPlus-coarse (docs/LATENTVAULT_PLAN.md §6): raw DDXPlus patients rendered with the
Pri-DDXPlus span vocabulary and question template, labelled with original and coarse authorized outputs.

    python scripts/lv_build_d1.py [--n_train 100000 --n_dev 5000 --n_test 20000 --seed 0]
      -> data/latent/d1/{train,dev,test}.jsonl, name_map.json, MANIFEST.json

Steps: (1) learn span-name -> evidence-code map by joining Pri-DDXPlus train records to raw train rows via
csv_index; (2) private set = span names restored in Pri-DDXPlus dev/test (test-time masking level);
(3) sample raw patients (train/validate/test splits -> train/dev/test), render, label dx/sys/urg/sev.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_llm.config import PROJECT_ROOT  # noqa: E402
from privacy_llm.latent import ddxplus as DX  # noqa: E402
from privacy_llm.latent import pri_data as P  # noqa: E402

OUT = PROJECT_ROOT / "data" / "latent" / "d1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=100000)
    ap.add_argument("--n_dev", type=int, default=5000)
    ap.add_argument("--n_test", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    folder = P.DATA_DIR / P.SPECS["ddxplus"].folder
    pri_train = P.read_json_or_lines(folder / "train_finetune.json")
    raw_train = DX.load_patients("train")
    raw_ev = [raw_train.EVIDENCES.iloc[int(x["csv_index"])] for x in pri_train]
    name_map = DX.learn_name_map(pri_train, raw_ev)
    weak = {n: v for n, v in name_map.items() if v["jaccard"] < 0.95}
    print(f"name map: {len(name_map)} names, {len(weak)} with Jaccard < 0.95: {list(weak.items())[:5]}")
    code2name = {}
    for n, v in sorted(name_map.items(), key=lambda kv: -kv[1]["jaccard"]):
        code2name.setdefault(v["code"], n)  # one name per code (highest Jaccard wins)
    antecedent_names = {n for n, v in name_map.items() if v["antecedent"]}
    private = {s for split in ("dev", "test") for r in P.load("ddxplus", split) for s in r.spans}
    print(f"private span types (dev/test masking): {len(private)}")
    (OUT / "name_map.json").write_text(json.dumps(name_map, indent=1, sort_keys=True))

    eng = {v["icd10"]: k for k, v in DX.conditions().items()}  # not used; keep names english below
    del eng
    manifest = {"seed": args.seed, "n_private_types": len(private), "splits": {}}
    rng = random.Random(args.seed)
    for split, raw_name, n in (("train", "train", args.n_train), ("dev", "validate", args.n_dev),
                               ("test", "test", args.n_test)):
        df = raw_train if raw_name == "train" else DX.load_patients(raw_name)
        idx = list(range(len(df)))
        rng.shuffle(idx)
        rows, path = [], OUT / f"{split}.jsonl"
        for i in idx:
            rec = DX.render_patient(df.iloc[i], code2name, antecedent_names, private, rng)
            if rec is None or not rec["restore"]:
                continue
            rec["raw_index"] = i
            for t in DX.TASKS:
                rec[t] = DX.coarse_label(rec["pathology"], t)
            rows.append(rec)
            if len(rows) == n:
                break
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        manifest["splits"][split] = {"raw_split": raw_name, "n": len(rows),
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(split, len(rows), flush=True)
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
