"""Aggregate SAR results for SAD vs baselines into a table (mean +- sd over seeds)."""
import json, glob, re, collections, sys
import numpy as np

R = "/home/bachdx2/DraftAnything/cl-fastweight/results/sad"
NAMES = {"custom_sad": "SAD (ours)", "custom_gdn": "Gated DeltaNet", "custom_kda": "KDA-style",
         "custom_nodecay": "DeltaNet", "gdn": "Gated DeltaNet (fla ref.)"}
rows = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(f"{R}/*.json"):
    m = re.search(r"/(\w+)_s(\d)\.json", f); k = m.group(1)
    d = json.load(open(f))
    if d["log"][-1][1] > 4.0:
        rows[k]["diverged"].append(1); continue
    for lam in [0.0, 0.25, 0.5, 0.75]:
        for seg in [4, 8]:
            e = d["eval"][f"lam{lam}_seg{seg}"]
            ages = {int(a): v for a, v in e["age_acc"].items()}
            rows[k][f"old_l{lam}_s{seg}"].append(ages[max(ages)])           # oldest segment, untouched keys
            rows[k][f"new_l{lam}_s{seg}"].append(ages[0])                   # newest segment
            rows[k][f"upd_l{lam}_s{seg}"].append(e["over_acc"])             # overwritten keys (latest value)
            rows[k][f"all_l{lam}_s{seg}"].append(np.mean(list(ages.values())))


def fmt(v):
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if v else "  -  "


cols = ["old_l0.0_s4", "old_l0.5_s4", "new_l0.5_s4", "upd_l0.5_s4", "old_l0.5_s8", "all_l0.5_s8", "upd_l0.75_s8"]
print("model".ljust(26) + " ".join(c.rjust(14) for c in cols) + "  n  diverged")
for k in ["custom_sad", "custom_gdn", "custom_kda", "custom_nodecay", "gdn"]:
    if k not in rows: continue
    r = rows[k]
    print(NAMES[k].ljust(26) + " ".join(fmt(r[c]).rjust(14) for c in cols) + f"  {len(r[cols[0]])}  {len(r['diverged'])}")
