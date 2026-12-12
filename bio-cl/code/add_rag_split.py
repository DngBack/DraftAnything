"""Add realistic, metadata-only version groups to the RAG evidence (in place).

No oracle version labels are used. From the pooled-retrieval passages (evidence["rag"]) and the year
stated in the question, we form:
  rag_tgt : passages from the most recent publication year that is <= the year the question asks about
            (for current queries this is simply the newest retrieved year)
  rag_oth : all other retrieved passages
If the question states no year, the newest retrieved year is the target.

Usage: python add_rag_split.py <conditions.jsonl>
"""
import json
import re
import sys


def query_year(q):
    m = re.search(r"issued in (\d{4})", q) or re.search(r"\b(19[5-9]\d|20[0-4]\d)\b", q)
    return int(m.group(1)) if m else None


def main(path):
    rows = [json.loads(l) for l in open(path)]
    stats = {"tgt_empty": 0, "oth_empty": 0}
    for r in rows:
        rag = r["evidence"]["rag"]
        years = [int(e["year"]) for e in rag if e.get("year")]
        qy = query_year(r["question"])
        eligible = [y for y in years if qy is None or y <= qy]
        ty = max(eligible) if eligible else (max(years) if years else None)
        tgt = [e for e in rag if e.get("year") and int(e["year"]) == ty]
        oth = [e for e in rag if not (e.get("year") and int(e["year"]) == ty)]
        r["evidence"]["rag_tgt"], r["evidence"]["rag_oth"] = tgt, oth
        stats["tgt_empty"] += not tgt
        stats["oth_empty"] += not oth
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(stats, "of", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
