"""Build blinded human-annotation sheets to validate the two LLM judges.

Task A (free-form judge): 200 answers, stratified 20 per (model x method) for Qwen3-8B and Qwen3-14B on the
  test split (valid queries only). The annotator sees the question, the answer and the two reference
  recommendations in the same order the judge saw, and picks 1, 2 or 3 (same instructions as the judge).
Task B (evidence-support judge): 100 (item, version) pairs, 50 current and 50 prior, drawn at random. The
  annotator sees the guideline excerpts and the candidate recommendation and answers Yes/No.

Method, model, version and judge labels are kept out of the sheets and written to key files.

Usage: python make_annotation.py   (paths are fixed relative to the repository)
"""
import json
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "annotation"
COND = ROOT / "data/processed/tempomed_conditions.jsonl"
FF = {"Qwen3-8B": ROOT / "results/ff_test_cands_judged.jsonl",
      "Qwen3-14B": ROOT / "results/ff14_test_judged.jsonl"}
FF_MISTRAL = ROOT / "results/ff_test_judged_mistral.jsonl"  # second judge, Qwen3-8B answers only
SUPPORT = ROOT / "results/support_qwen3_32b.jsonl"
GENS = {"Qwen3-8B": [ROOT / "results/ff_qwen3_8b.jsonl", ROOT / "results/ff_test_tuned.jsonl"],
        "Qwen3-14B": [ROOT / "results/ff14_test_merged.jsonl"]}
METHODS = ("closed", "route", "both", "cad", "rcd")
PER_CELL = 20
N_SUPPORT = 50  # per version


def sheet(wb, title, header, rows, widths):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append(r)
    for col, w in zip("ABCDEFGH", widths):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"


def main():
    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(COND))}
    rng = random.Random(2027)
    OUT.mkdir(exist_ok=True)

    # ---- Task A
    mistral = {(r["idx"], r["variant"], r["method"]): r["label"] for r in map(json.loads, open(FF_MISTRAL))}
    answers = {}
    for model, paths in GENS.items():
        for p in paths:
            for r in map(json.loads, open(p)):
                answers[(model, r["idx"], r["variant"], r["method"])] = r["answer"]
    picked = []
    for model, path in FF.items():
        rows = [r for r in map(json.loads, open(path))
                if r["variant"] == "current" or meta[(r["idx"], r["variant"])]["hist_valid"]]
        for m in METHODS:
            cell = sorted((r for r in rows if r["method"] == m), key=lambda r: (str(r["idx"]), r["variant"]))
            picked += [(model, r) for r in rng.sample(cell, PER_CELL)]
    rng.shuffle(picked)
    a_rows, a_key = [], []
    for n, (model, g) in enumerate(picked, 1):
        r = meta[(g["idx"], g["variant"])]
        cur, pri = r["options"][r["cur_letter"]], r["options"][r["prior_letter"]]
        # identical ordering rule to judge_freeform.py
        flip = random.Random(g["idx"] * 7 + (g["variant"] == "historical")).random() < 0.5
        r1, r2 = (pri, cur) if flip else (cur, pri)
        ans = answers[(model, g["idx"], g["variant"], g["method"])]
        assert ans == g.get("answer", ans)
        a_rows.append([f"A{n:03d}", r["question"], ans, r1, r2, "", ""])
        a_key.append({"id": f"A{n:03d}", "model": model, "idx": g["idx"], "variant": g["variant"],
                      "method": g["method"], "ref1": "PRIOR" if flip else "CURRENT",
                      "ref2": "CURRENT" if flip else "PRIOR", "judge_qwen": g["label"],
                      "judge_mistral": mistral.get((g["idx"], g["variant"], g["method"])) if model == "Qwen3-8B" else None})

    # ---- Task B
    sup = {r["idx"]: r for r in map(json.loads, open(SUPPORT))}
    items = sorted({i for (i, v) in meta if v == "current"}, key=str)
    b_pairs = [(i, "current") for i in rng.sample(items, N_SUPPORT)] + [(i, "prior") for i in rng.sample(items, N_SUPPORT)]
    rng.shuffle(b_pairs)
    b_rows, b_key = [], []
    for n, (i, ver) in enumerate(b_pairs, 1):
        r = meta[(i, "current")]
        letter = r["cur_letter"] if ver == "current" else r["prior_letter"]
        ev = "\n\n".join(f"[Excerpt {k + 1}] {e['text']}" for k, e in enumerate(r["evidence"][ver])) or "(no excerpts)"
        b_rows.append([f"B{n:03d}", ev, r["options"][letter], "", ""])
        p = sup[i]["cur_supported" if ver == "current" else "prior_supported"]
        b_key.append({"id": f"B{n:03d}", "idx": i, "version": ver, "judge_p_yes": p, "judge": "Yes" if p >= 0.5 else "No"})

    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, "A_freeform", ["id", "question", "answer", "reference_1", "reference_2", "label (1/2/3)", "comment"],
          a_rows, [7, 60, 60, 45, 45, 12, 25])
    sheet(wb, "B_support", ["id", "guideline_excerpts", "candidate_recommendation", "label (Yes/No)", "comment"],
          b_rows, [7, 100, 50, 12, 25])
    wb.save(OUT / "annotation_sheet.xlsx")
    with open(OUT / "key_A.jsonl", "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in a_key)
    with open(OUT / "key_B.jsonl", "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in b_key)
    print(f"task A {len(a_rows)} rows, task B {len(b_rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
