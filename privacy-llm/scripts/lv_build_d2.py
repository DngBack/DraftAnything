"""Build D2 = Pri-MedQA candidates (lexicon tagger; LLM + human verification pending, PLAN §6).

    python scripts/lv_build_d2.py [--sources medqa,medmcqa]  -> data/latent/d2/{train,dev,test}.jsonl + MANIFEST.json
Keeps vignettes with >= 1 sensitive span whose redaction keeps >= 60% of the text (M.MIN_KEPT). MedQA: dev = 1000 items held out from MedQA train (seed 0), test =
MedQA test. MedMCQA (patient vignettes, single answer): train split -> 80/10/10 train/dev/test (seed 0),
validation split -> test. Every record carries `source` and a unique `uid`.
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_llm.config import PROJECT_ROOT  # noqa: E402
from privacy_llm.latent import medqa as M  # noqa: E402

OUT = PROJECT_ROOT / "data" / "latent" / "d2"


def build(rows, source, split):
    out = []
    for i, r in enumerate(rows):
        spans = M.tag(r["question"])
        if not spans:
            continue
        redacted = M.redact(r["question"], spans)
        if len(redacted) < M.MIN_KEPT * len(r["question"]):
            continue
        opts = r["options"]
        out.append({"uid": f"{source}-{split}-{i}", "source": source, "id": i, "question": r["question"],
                    "redacted": redacted, "generalized": M.generalize(r["question"], spans), "spans": spans,
                    "categories": sorted({s["category"] for s in spans}), "options": [opts[k] for k in sorted(opts)],
                    "answer": r["answer"], "answer_idx": r["answer_idx"], "meta_info": r.get("meta_info")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="medqa,medmcqa")
    args = ap.parse_args()
    sources = args.sources.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "dev": [], "test": []}
    rng = random.Random(0)
    if "medqa" in sources:
        train_all, test = M.load("train"), M.load("test")
        idx = list(range(len(train_all)))
        rng.shuffle(idx)
        dev_ids = set(idx[:1000])
        splits["train"] += build([r for i, r in enumerate(train_all) if i not in dev_ids], "medqa", "train")
        splits["dev"] += build([r for i, r in enumerate(train_all) if i in dev_ids], "medqa", "dev")
        splits["test"] += build(test, "medqa", "test")
    if "medmcqa" in sources:
        rows = M.load_medmcqa("train")
        rng2 = random.Random(0)
        rng2.shuffle(rows)
        n = len(rows)
        splits["train"] += build(rows[: int(0.8 * n)], "medmcqa", "train")
        splits["dev"] += build(rows[int(0.8 * n): int(0.9 * n)], "medmcqa", "dev")
        splits["test"] += build(rows[int(0.9 * n):] , "medmcqa", "test")
        splits["test"] += build(M.load_medmcqa("validation"), "medmcqa", "valtest")
    manifest = {"sources": {"medqa": "GBaker/MedQA-USMLE-4-options@" + (M.MEDQA_DIR / "REVISION").read_text().strip(),
                            "medmcqa": "openlifescienceai/medmcqa@" + (M.MEDMCQA_DIR / "REVISION").read_text().strip()},
                "tagger": "lexicon v0.1 (privacy_llm/latent/medqa.py)", "splits": {}}
    for name, rows in splits.items():
        path = OUT / f"{name}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        cats = collections.Counter(c for r in rows for c in r["categories"])
        src = collections.Counter(r["source"] for r in rows)
        manifest["splits"][name] = {"n": len(rows), "by_source": dict(src), "categories": dict(cats.most_common()),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(name, len(rows), dict(src), dict(cats.most_common()))
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
