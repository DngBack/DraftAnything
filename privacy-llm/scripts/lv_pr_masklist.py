"""Write the span-type list that PrivacyRestore's bankTopHeads.py expects (--mask_symptoms_path).

    python scripts/lv_pr_masklist.py ddxplus runs/lv/pr/ddxplus/mask_evidences.pkl

The released evidences_list.pkl is never unpickled (untrusted); we rebuild the list from the JSON
records (sorted union of private spans over train/dev/test) and pickle our own plain list of str.
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_llm.latent import pri_data as P  # noqa: E402


def main(ds: str, out: str) -> None:
    vocab = P.span_vocab(*(P.load(ds, s) for s in ("train", "dev", "test")))
    assert all(isinstance(s, str) for s in vocab)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(list(vocab), f)
    print(f"{ds}: {len(vocab)} span types -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
