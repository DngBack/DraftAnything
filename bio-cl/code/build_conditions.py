"""Build evaluation instances for the evidence-condition study on TempoMed-Bench.

For every TempoMed item we create two query variants:
  current    : the original question (gold = current-guideline option)
  historical : year swapped to the prior guideline year (gold = prior-guideline option)

and attach evidence for six conditions:
  closed     : no evidence
  prior      : top-k passages from the PRIOR guideline full text
  current    : top-k passages from the CURRENT guideline full text (oracle document)
  both       : prior + current passages, each labelled with its publication year
  rag        : top-k passages retrieved by BM25 from the pooled corpus of all guidelines
  rag_latest : the rag passages re-ordered newest-first (metadata rule)

Passage selection uses the question stem plus ALL answer options as the query, so it is
symmetric with respect to the gold answer. Options are shuffled with a fixed seed per item.

Usage: python build_conditions.py <tempomed_jsonl> <pubmed_json> <pmc_json> <out_jsonl>
"""
import json
import math
import random
import re
import sys
from collections import Counter

K_DOC = 3        # passages per document in prior/current/both
K_RAG = 5        # passages for pooled retrieval
MAX_CHARS = 1200  # per passage

STOP = set("the a an of and or to in for on with by is are be as at from that this which it its was were may should not no".split())


def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tok(d) for d in docs]
        self.N = len(self.docs)
        self.avg = sum(map(len, self.docs)) / max(self.N, 1)
        df = Counter(w for d in self.docs for w in set(d))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def scores(self, q):
        qt = tok(q)
        out = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for w in qt:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


def load_concat(path):
    s = open(path).read()
    dec, i, out = json.JSONDecoder(), 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out


def doc_paragraphs(pmid, pubmed, pmc):
    paras = [p["text"] for p in pmc.get(pmid, {}).get("paragraphs", [])]
    if not paras and pubmed.get(pmid, {}).get("abstract"):
        paras = [pubmed[pmid]["abstract"]]
    return [p[:MAX_CHARS] for p in paras]


def top_k(paras, query, k):
    if not paras:
        return []
    sc = BM25(paras).scores(query)
    idx = sorted(range(len(paras)), key=lambda i: -sc[i])[:k]
    return [paras[i] for i in sorted(idx)]  # keep document order


def swap_year(q, cur, prior):
    q2 = re.sub(rf"(issued in ){cur}(\b)", rf"\g<1>{prior}\2", q)
    if q2 == q:
        q2 = re.sub(rf"\b{cur}\b", str(prior), q, count=1)
    return q2


def main(src, pubmed_path, pmc_path, out):
    items = load_concat(src)
    pubmed, pmc = json.load(open(pubmed_path)), json.load(open(pmc_path))

    # pooled corpus for realistic retrieval
    pool, pool_meta = [], []
    for pmid in pmc:
        yr = pubmed.get(pmid, {}).get("year")
        for p in doc_paragraphs(pmid, pubmed, pmc):
            pool.append(p)
            pool_meta.append((pmid, yr))
    print("pooled passages", len(pool))
    bm_pool = BM25(pool)

    n_written = 0
    with open(out, "w") as f:
        for it in items:
            a = it["Answer"]
            opts = {"cur": a["Choice_A"], "prior": a["Choice_B"], "d1": a["Choice_C"], "d2": a["Choice_D"]}
            rng = random.Random(1000 + it["idx"])
            keys = list(opts)
            rng.shuffle(keys)
            letters = "ABCD"
            options = {letters[i]: opts[k] for i, k in enumerate(keys)}
            role = {letters[i]: k for i, k in enumerate(keys)}
            options["E"] = "I do not know the answer"
            role["E"] = "idk"
            inv = {v: k for k, v in role.items()}

            pc, pp = str(it["PMID_current"]), str(it["PMID_prior"])
            yc, yp = it["Year_current"], it["Year_prior"]
            query = it["Question"] + " " + " ".join(opts.values())
            cur_ev = top_k(doc_paragraphs(pc, pubmed, pmc), query, K_DOC)
            pri_ev = top_k(doc_paragraphs(pp, pubmed, pmc), query, K_DOC)

            sc = bm_pool.scores(query)
            ridx = sorted(range(len(pool)), key=lambda i: -sc[i])[:K_RAG]
            rag = [{"text": pool[i], "pmid": pool_meta[i][0], "year": pool_meta[i][1]} for i in ridx]
            rag_latest = sorted(rag, key=lambda r: -(int(r["year"]) if r["year"] else 0))

            ev = {
                "closed": [],
                "prior": [{"text": t, "year": yp} for t in pri_ev],
                "current": [{"text": t, "year": yc} for t in cur_ev],
                "both": [{"text": t, "year": yp} for t in pri_ev] + [{"text": t, "year": yc} for t in cur_ev],
                "rag": [{"text": r["text"], "year": r["year"]} for r in rag],
                "rag_latest": [{"text": r["text"], "year": r["year"]} for r in rag_latest],
            }
            rag_has_cur = any(r["pmid"] == pc for r in rag)
            rag_has_prior = any(r["pmid"] == pp for r in rag)

            for variant, question, gold_role in (
                ("current", it["Question"], "cur"),
                ("historical", swap_year(it["Question"], yc, yp), "prior"),
            ):
                rec = {
                    "idx": it["idx"], "variant": variant, "question": question,
                    "options": options, "role": role,
                    "gold": inv[gold_role], "cur_letter": inv["cur"], "prior_letter": inv["prior"],
                    "year_current": yc, "year_prior": yp,
                    "has_cur_doc": bool(cur_ev), "has_prior_doc": bool(pri_ev),
                    "rag_has_cur": rag_has_cur, "rag_has_prior": rag_has_prior,
                    "evidence": ev,
                }
                f.write(json.dumps(rec) + "\n")
                n_written += 1
    print("instances", n_written)


if __name__ == "__main__":
    main(*sys.argv[1:5])
