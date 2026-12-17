"""Version-aware retrieval (VRAG) with known current/historical query type.

For each query with stated year qy (newest corpus year if none):
  eligible  = pooled passages from documents published <= qy
  S         = top-10 BM25 passages among eligible
  ty        = newest publication year in S
  vrag_tgt  = top-3 passages of S published in ty
  vrag_oth  = top-3 BM25 passages from a different version: for current queries, eligible passages
              published before ty; for historical queries, passages published after qy (newer versions)
  vrag_all  = vrag_oth + vrag_tgt (each labelled with its year)
The contrast direction uses the benchmark current/historical label. Adds fields in place.

Usage: python add_vrag.py <conditions.jsonl> <pubmed.json> <pmc.json>
"""
import json
import re
import sys

sys.path.insert(0, "code")
from build_conditions import BM25, doc_paragraphs  # noqa: E402


def qyear(q):
    m = re.search(r"issued in (\d{4})", q) or re.search(r"\b(19[5-9]\d|20[0-4]\d)\b", q)
    return int(m.group(1)) if m else None


def main(path, pubmed_path, pmc_path):
    pubmed, pmc = json.load(open(pubmed_path)), json.load(open(pmc_path))
    pool, years, pmids = [], [], []
    for pmid in pmc:
        y = pubmed.get(pmid, {}).get("year")
        if not y:
            continue
        for p in doc_paragraphs(pmid, pubmed, pmc):
            pool.append(p)
            years.append(int(y))
            pmids.append(pmid)
    bm = BM25(pool)
    newest = max(years)
    rows = [json.loads(l) for l in open(path)]
    cache = {}
    st = {"tgt_has_target_doc": 0, "n": 0, "oth_empty": 0}
    for r in rows:
        opts = " ".join(v for k, v in r["options"].items() if k != "E")
        query = r["question"] + " " + opts
        qy = qyear(r["question"]) or newest
        key = (r["idx"], qy)
        if key not in cache:
            sc = bm.scores(query)
            order = sorted(range(len(pool)), key=lambda i: -sc[i])
            elig = [i for i in order if years[i] <= qy][:10]
            ty = max(years[i] for i in elig) if elig else newest
            tgt = [i for i in elig if years[i] == ty][:3]
            if r["variant"] == "current":
                oth = [i for i in order if years[i] < ty][:3]
            else:
                oth = [i for i in order if years[i] > qy][:3]
            cache[key] = (tgt, oth)
        tgt, oth = cache[key]
        E = lambda ids: [{"text": pool[i], "year": years[i]} for i in ids]
        r["evidence"]["vrag_tgt"], r["evidence"]["vrag_oth"] = E(tgt), E(oth)
        r["evidence"]["vrag_all"] = E(oth) + E(tgt)
        target_pmid = r["pmid_current"] if r["variant"] == "current" else r["pmid_prior"]
        st["tgt_has_target_doc"] += any(pmids[i] == target_pmid for i in tgt)
        st["oth_empty"] += not oth
        st["n"] += 1
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(st)


if __name__ == "__main__":
    main(*sys.argv[1:4])
