"""Fetch PMC open-access full text (as paragraphs) for the TempoMed guideline PMIDs.

Usage: python fetch_pmc.py <pubmed_json> <out_json>
"""
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def get(url, params):
    q = urllib.parse.urlencode({**params, "tool": "research-script"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{url}?{q}", timeout=90) as r:
                return r.read()
        except Exception as e:
            print("retry", e)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("failed")


def pmid_to_pmcid(pmids):
    out = {}
    for i in range(0, len(pmids), 150):
        data = json.loads(get(IDCONV, {"ids": ",".join(pmids[i:i + 150]), "format": "json"}))
        for rec in data.get("records", []):
            if rec.get("pmcid"):
                out[str(rec["pmid"])] = rec["pmcid"]
        time.sleep(0.4)
    return out


def paragraphs(article):
    paras = []
    body = article.find(".//body")
    if body is None:
        return paras
    for sec in body.iter("sec"):
        title = sec.findtext("title") or ""
        for p in sec.findall("p"):
            t = " ".join("".join(p.itertext()).split())
            if len(t) > 40:
                paras.append({"section": title, "text": t})
    if not paras:
        for p in body.iter("p"):
            t = " ".join("".join(p.itertext()).split())
            if len(t) > 40:
                paras.append({"section": "", "text": t})
    return paras


def main(src, out):
    pubmed = json.load(open(src))
    pmids = sorted(pubmed)
    m = pmid_to_pmcid(pmids)
    print("PMIDs", len(pmids), "with PMCID", len(m))
    inv = {v: k for k, v in m.items()}
    res = {}
    ids = list(inv)
    for i in range(0, len(ids), 20):
        root = ET.fromstring(get(EFETCH, {"db": "pmc", "id": ",".join(x.replace("PMC", "") for x in ids[i:i + 20]), "retmode": "xml"}))
        for art in root.iter("article"):
            pmcid = None
            for aid in art.iter("article-id"):
                if aid.get("pub-id-type") in ("pmc", "pmcid"):
                    v = aid.text.strip()
                    pmcid = v if v.startswith("PMC") else "PMC" + v
            if pmcid in inv:
                res[inv[pmcid]] = {"pmcid": pmcid, "paragraphs": paragraphs(art)}
        time.sleep(0.5)
        if i % 100 == 0:
            print(i, len(res))
    json.dump(res, open(out, "w"))
    nonempty = sum(1 for v in res.values() if v["paragraphs"])
    print("full text docs", len(res), "with paragraphs", nonempty)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
