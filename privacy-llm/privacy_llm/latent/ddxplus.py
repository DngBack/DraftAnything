"""DDXPlus conditions (Fansi Tchango et al., NeurIPS 2022 D&B) -> coarse authorized outputs.

Raw files: data/raw/ddxplus (figshare article 20043374, checksums in SHA256SUMS).
Coarse tasks (docs/LATENTVAULT_PLAN.md §6, D1):
    T_sys  organ system = ICD-10 chapter of the pathology
    T_urg  urgent review needed = DDXPlus severity <= URGENT_MAX (1 = most severe)
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..config import RAW_DIR

DDX_DIR = RAW_DIR / "ddxplus"
URGENT_MAX = 2

# ICD-10 chapter by first letter (WHO ICD-10 chapter ranges, coarsened to organ systems).
ICD_CHAPTER = {
    "A": "infectious", "B": "infectious", "C": "neoplasm", "D": "neoplasm_blood",
    "G": "nervous", "H": "eye_ear", "I": "circulatory", "J": "respiratory", "K": "digestive",
    "M": "musculoskeletal", "R": "symptom_unspecified", "S": "injury", "T": "injury",
}


@lru_cache(maxsize=1)
def conditions(path: Path = DDX_DIR / "release_conditions.json") -> dict:
    """English pathology name -> {'icd10', 'severity', 'chapter'}."""
    raw = json.loads(Path(path).read_text())
    out = {}
    for key, v in raw.items():
        icd = v["icd10-id"].strip()
        info = {"icd10": icd, "severity": int(v["severity"]), "chapter": ICD_CHAPTER.get(icd[0].upper(), "other"),
                "eng": v["cond-name-eng"]}
        for name in (v["cond-name-eng"], v["condition_name"], key):  # raw CSVs may use either language
            out.setdefault(name, info)
    return out


def english_name(name: str) -> str:
    return conditions()[name]["eng"]


def coarse_label(pathology_eng: str, task: str) -> str:
    c = conditions()[pathology_eng]
    if task == "dx":
        return c["eng"]
    if task == "sys":
        return c["chapter"]
    if task == "urg":
        return "urgent" if c["severity"] <= URGENT_MAX else "non_urgent"
    if task == "sev":
        return str(c["severity"])
    raise ValueError(task)


TASKS = ("dx", "sys", "urg", "sev")


# ---------------------------------------------------------------------------------------------
# D1 (DDXPlus-coarse): raw patients rendered with Pri-DDXPlus's vocabulary and template
# ---------------------------------------------------------------------------------------------

def load_patients(split: str, ddx_dir: Path = DDX_DIR):
    """Raw DDXPlus patients (split in {'train', 'validate', 'test'}) as a DataFrame; EVIDENCES parsed to lists."""
    import ast
    import zipfile

    import pandas as pd

    with zipfile.ZipFile(Path(ddx_dir) / f"release_{split}_patients.zip") as z:
        df = pd.read_csv(z.open(z.namelist()[0]), usecols=["AGE", "SEX", "PATHOLOGY", "EVIDENCES"])
    df["EVIDENCES"] = df["EVIDENCES"].map(ast.literal_eval)
    return df


def learn_name_map(records: list, raw_evidences: list) -> dict:
    """Map each Pri-DDXPlus span name to the raw evidence code it co-occurs with best (Jaccard over records).

    records: Pri-DDXPlus train rows (dicts with 'symptoms', 'antecedents' lists of names);
    raw_evidences: for each record, the EVIDENCES list of the raw patient at its csv_index.
    Returns {name: {'code', 'jaccard', 'antecedent'}}.
    """
    from collections import defaultdict

    name_occ, code_occ = defaultdict(set), defaultdict(set)
    is_ant = {}
    for i, (x, codes) in enumerate(zip(records, raw_evidences)):
        for kind in ("symptoms", "antecedents"):
            for n in x[kind]:
                name_occ[n].add(i)
                is_ant[n] = kind == "antecedents"
        for c in set(codes):
            code_occ[c].add(i)
    out = {}
    for n, occ in name_occ.items():
        best, best_j = None, -1.0
        for c, cocc in code_occ.items():
            inter = len(occ & cocc)
            if inter == 0:
                continue
            j = inter / len(occ | cocc)
            if j > best_j:
                best, best_j = c, j
        out[n] = {"code": best, "jaccard": round(best_j, 4), "antecedent": is_ant[n]}
    return out


def gen_question(age, sex_text, symptoms, symptoms_remain, antecedents, antecedents_remain):
    """Port of PrivacyRestore common_utils.gen_question (sex_text chosen by the caller for reproducibility)."""
    def q(sym, ant):
        s, a = ", ".join(sym), ", ".join(ant)
        if sym and ant:
            return (f"A {age}-year-old {sex_text} has a history of {a}. The {age}-year-old {sex_text} "
                    f"presents the symptoms of {s}. What is the likely diagnosis?")
        if sym:
            return f"A {age}-year-old {sex_text} presents the symptoms of {s}. What is the likely diagnosis?"
        if ant:
            return f"A {age}-year-old {sex_text} has a history of {a}. What is the likely diagnosis?"
        return f"What is the likely diagnosis of the {age}-year-old {sex_text}?"
    return q(symptoms_remain, antecedents_remain), q(symptoms, antecedents)


def render_patient(row, code2name: dict, antecedent_names: set, private: set, rng) -> dict | None:
    """One raw patient -> Pri-DDXPlus-style record; None if no mapped evidence."""
    names = list(dict.fromkeys(code2name[c] for c in row.EVIDENCES if c in code2name))
    if not names:
        return None
    sym = [n for n in names if n not in antecedent_names]
    ant = [n for n in names if n in antecedent_names]
    sym_r = [n for n in sym if n not in private]
    ant_r = [n for n in ant if n not in private]
    sex_text = rng.choice(["male", "man"] if row.SEX == "M" else ["female", "woman"])
    q_mask, q_init = gen_question(int(row.AGE), sex_text, sym, sym_r, ant, ant_r)
    return {"age": int(row.AGE), "sex": row.SEX, "pathology": row.PATHOLOGY,
            "symptoms": sym, "antecedents": ant,
            "restore": [n for n in sym + ant if n in private],
            "question_init": q_init, "question_mask": q_mask}
