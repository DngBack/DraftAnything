"""Download FineWeb-Edu sample shards and tokenize to a uint16 memmap (Llama 32k tokenizer)."""
import os, sys, numpy as np, subprocess
from multiprocessing import Pool

DATA = "/home/bachdx2/DraftAnything/cl-fastweight/data"
TOK = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
SHARDS = ["000_00000", "001_00000"]
_tok = None


def init():
    global _tok
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(TOK)


def enc(texts):
    out = _tok(texts, add_special_tokens=False).input_ids
    eos = _tok.eos_token_id
    return np.concatenate([np.array(ids + [eos], dtype=np.uint16) for ids in out])


def main():
    os.makedirs(DATA, exist_ok=True)
    import pyarrow.parquet as pq
    for s in SHARDS:
        p = f"{DATA}/{s}.parquet"
        if not os.path.exists(p):
            url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{s}.parquet"
            subprocess.run(["curl", "-sL", "-o", p, url], check=True)
    texts = []
    for s in SHARDS:
        texts += pq.read_table(f"{DATA}/{s}.parquet", columns=["text"]).column("text").to_pylist()
    print("docs", len(texts), flush=True)
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    with Pool(48, initializer=init) as pool:
        arrs = pool.map(enc, chunks, chunksize=1)
    ids = np.concatenate(arrs)
    n_val = 5_000_000
    ids[:-n_val].tofile(f"{DATA}/train.bin"); ids[-n_val:].tofile(f"{DATA}/val.bin")
    print("tokens", len(ids), flush=True)


if __name__ == "__main__":
    main()
