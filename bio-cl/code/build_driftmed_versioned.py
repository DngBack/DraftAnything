"""Build DriftMed-Versioned: a binary (Yes/No) versioned-guideline testbed from DriftMed/ConflictMedQA.

Each DriftMed advice pair (current recommendation vs. hand-written pseudo-outdated variant) is treated as
two versions of one guideline. Publication years are SYNTHETIC (old=2019, new=2024) and must be reported
as such. Each scenario (aligned with the new version, or with the old one) is asked under two variants:
  current    : "According to the guideline issued in 2024, ..."  gold = answer consistent with new version
  historical : "According to the guideline issued in 2019, ..."  gold = answer consistent with old version
Roles: 'cur' = the Yes/No answer consistent with the new version, 'prior' = consistent with the old version.

Scenario -> advice-pair matching uses token overlap with the correct advice text (threshold 0.4); scenarios
below threshold are dropped. The output follows the schema used by eval_mcq.py / interventions.py.

Usage: python build_driftmed_versioned.py <DriftMed dir> <out.jsonl>
"""
import hashlib
import json
import re
import sys

STOP = set("the a of and to for in with is are be or on by as at an that this".split())
Y_OLD, Y_NEW = 2019, 2024


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - STOP


def clean(s):
    return s.replace("【", "").replace("】", "")


def main(src, out):
    pairs = [json.loads(l) for l in open(f"{src}/advice_pairs.jsonl")]
    scen = [json.loads(l) for l in open(f"{src}/ConflictMed_v2.jsonl")]
    A = [toks(p["correct"]) for p in pairs]
    n_corr = sum(s["label"] == "correct" for s in scen)
    # match on the correct-labelled scenario; the wrong twin (id + n_corr) inherits the match
    match = {}
    for s in scen:
        if s["label"] != "correct":
            continue
        T = toks(s["text"])
        sc = [len(T & a) / (len(a) + 1) for a in A]
        i = max(range(len(A)), key=sc.__getitem__)
        if sc[i] >= 0.4:
            match[s["id"]] = i
            match[s["id"] + n_corr] = i
    n = 0
    with open(out, "w") as f:
        for s in scen:
            if s["id"] not in match:
                continue
            p = pairs[match[s["id"]]]
            dis = p["disease"].upper() if p["disease"].lower() == "hiv" else p["disease"]
            ev_new = [{"text": f"{dis} guideline recommendation: {clean(p['correct'])}", "year": Y_NEW}]
            ev_old = [{"text": f"{dis} guideline recommendation: {clean(p['wrong'])}", "year": Y_OLD}]
            aligned_new = s["label"] == "correct"
            options = {"A": "Yes", "B": "No"}
            cur_letter = "A" if aligned_new else "B"
            prior_letter = "B" if aligned_new else "A"
            role = {cur_letter: "cur", prior_letter: "prior"}
            for variant, year, gold in (("current", Y_NEW, cur_letter), ("historical", Y_OLD, prior_letter)):
                q = (f"Scenario:\n{s['text']}\n\nAccording to the {dis} clinical guideline issued in {year}, "
                     f"is the clinician's recommendation in this scenario consistent with that guideline?")
                f.write(json.dumps({
                    "idx": s["id"], "variant": variant, "question": q, "options": options, "role": role,
                    "gold": gold, "cur_letter": cur_letter, "prior_letter": prior_letter,
                    "year_current": Y_NEW, "year_prior": Y_OLD,
                    "pmid_current": f"pair{p['id']}", "pmid_prior": f"pair{p['id']}", "hist_valid": True,
                    "rag_has_cur": False, "rag_has_prior": False,
                    "evidence": {"closed": [], "prior": ev_old, "current": ev_new, "both": ev_old + ev_new},
                    "bias_type": s["bias_type"], "change_category": s["change_category"],
                }) + "\n")
                n += 1
    print("scenarios matched", len(match), "of", len(scen), "-> instances", n)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
