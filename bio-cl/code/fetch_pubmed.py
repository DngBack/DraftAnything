"""Fetch PubMed titles/abstracts for the PMIDs referenced by TempoMed-Bench.

Usage: python fetch_pubmed.py <tempomed_jsonl> <out_json>
"""
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def load_concatenated_json(path):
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


def fetch_batch(pmids):
    q = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": "research-script"})
    with urllib.request.urlopen(f"{EUTILS}?{q}", timeout=60) as r:
        root = ET.fromstring(r.read())
    res = {}
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.iter("AbstractText"):
            label = ab.get("Label")
            txt = "".join(ab.itertext()).strip()
            parts.append(f"{label}: {txt}" if label else txt)
        year = art.findtext(".//PubDate/Year") or art.findtext(".//ArticleDate/Year")
        res[pmid] = {"title": title, "abstract": "\n".join(parts), "year": year}
    return res


def main(src, out):
    items = load_concatenated_json(src)
    pmids = sorted({str(x[k]) for x in items for k in ("PMID_current", "PMID_prior")})
    print(len(items), "items,", len(pmids), "unique PMIDs")
    res = {}
    for i in range(0, len(pmids), 150):
        for attempt in range(3):
            try:
                res.update(fetch_batch(pmids[i:i + 150]))
                break
            except Exception as e:  # network hiccup: back off and retry
                print("retry", i, e)
                time.sleep(3)
        time.sleep(0.5)
    json.dump(res, open(out, "w"), indent=1)
    missing = [p for p in pmids if p not in res]
    empty = [p for p, v in res.items() if not v["abstract"]]
    print("fetched", len(res), "missing", len(missing), "no-abstract", len(empty))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
