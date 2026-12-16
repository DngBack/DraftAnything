"""Add PMIDs and a validity flag for historical queries to the conditions file (in place).

hist_valid is False when the year swap failed, the historical question still mentions the current
guideline year, or both versions share the same year; such historical queries are excluded.
"""
import json
import sys

sys.path.insert(0, "code")
from build_conditions import load_concat

raw = {it["idx"]: it for it in load_concat(sys.argv[1])}
rows = [json.loads(l) for l in open(sys.argv[2])]
cur_q = {r["idx"]: r["question"] for r in rows if r["variant"] == "current"}
n_bad = 0
for r in rows:
    it = raw[r["idx"]]
    r["pmid_current"], r["pmid_prior"] = str(it["PMID_current"]), str(it["PMID_prior"])
    valid = (it["Year_current"] != it["Year_prior"]
             and cur_q[r["idx"]] != (r["question"] if r["variant"] == "historical" else "")
             and str(it["Year_current"]) in cur_q[r["idx"]])
    if r["variant"] == "historical":
        valid = valid and str(it["Year_current"]) not in r["question"]
    r["hist_valid"] = bool(valid)
    n_bad += r["variant"] == "historical" and not valid
with open(sys.argv[2], "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("historical queries flagged invalid:", n_bad)
