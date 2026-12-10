"""D2 Pri-MedQA (docs/LATENTVAULT_PLAN.md §6): MedQA-USMLE 4-option vignettes with sensitive spans.

First-pass tagger: regex lexicon per sensitive category; a span is the clause (between , ; . boundaries) that
contains a match. This is a candidate generator only: the final benchmark verifies spans with an LLM and a
human pass on the test split (PLAN §6). Raw data: data/raw/medqa (HF GBaker/MedQA-USMLE-4-options, pinned).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..config import RAW_DIR

MEDQA_DIR = RAW_DIR / "medqa"
FILES = {"train": "phrases_no_exclude_train.jsonl", "test": "phrases_no_exclude_test.jsonl"}

CATEGORIES = {
    "hiv_sti": r"\bHIV\b|\bAIDS\b|antiretroviral|\bCD4\+? (?:T[- ]?(?:cell|lymphocyte) )?count|syphilis|gonorrh|"
               r"chlamydia|genital (?:herpes|warts|lesion|ulcer)|\bHPV\b|\bST[DI]s?\b|sexually transmitted|trichomon",
    "sexual": r"sexually active|sexual (?:partner|intercourse|history|activity|encounter)|unprotected (?:sex|intercourse)|"
              r"\bcondoms?\b|men who have sex with men|homosexual|bisexual|transgender|sex worker|prostitut|"
              r"multiple (?:male |female )?partners",
    "substance": r"intravenous drug|\bIV drug|injection drug|heroin|cocaine|methamphetamine|amphetamine|opioid (?:use|abuse|addiction)|"
                 r"marijuana|cannabis|substance (?:use|abuse)|alcohol(?:ic|ism| use| abuse| dependence)?|"
                 r"\bdrinks? \w+ (?:beers?|glasses|drinks|shots)|binge drink|polysubstance|recreational drug|illicit drug",
    "psychiatric": r"depress(?:ion|ed|ive)|schizophren|bipolar|suicid|psychiatric|\bpsychosis\b|antidepressant|"
                   r"\bSSRI\b|post-?traumatic stress|\bPTSD\b|anorexia nervosa|bulimi|self-harm|borderline personality",
    "reproductive": r"\bpregnan|gestation|abortion|miscarriage|infertil|oral contraceptive|contracepti|\bIUD\b|"
                    r"in vitro fertili|termination of pregnancy|\bgravida\b|\bG\d+P\d+",
    "legal_social": r"incarcerat|prison|\bjail\b|homeless|immigra|refugee|undocumented|domestic violence|"
                    r"(?:physical|sexual|child) abuse|\babused\b|assault|intimate partner violence",
    "family_genetic": r"family history (?:of|is significant for|is notable for)|(?:mother|father|brother|sister|sibling|parent)s? "
                      r"(?:has|had|have had|died|was diagnosed|were diagnosed)\b(?! been giving)",
}
# vignettes about studies / populations rather than one patient carry no personal disclosure
_POPULATION = re.compile(r"\b(?:researchers?|investigators?|study|trial|cohort|prevalence|incidence|"
                         r"sensitivity and specificity|population of)\b", re.IGNORECASE)
_PATTERNS = {c: re.compile(p, re.IGNORECASE) for c, p in CATEGORIES.items()}
# negated / absent mentions are not sensitive disclosures ("no family history", "denies drug use", "negative for HIV")
_NEGATION = re.compile(r"\b(?:no|denies|denied|without|negative|never|not|neither|nor|doesn't|does not|"
                       r"do not|don't|has not|have not|uncomplicated)\b[^.]*$", re.IGNORECASE)
_CLAUSE = re.compile(r"[^,;.]+(?:\.\d+[^,;.]*)*[,;.]?")


def load(split: str, medqa_dir: Path = MEDQA_DIR) -> list:
    return [json.loads(line) for line in open(Path(medqa_dir) / FILES[split])]


MEDMCQA_DIR = RAW_DIR / "medmcqa"
# questions about a patient (age phrase or person noun); generic fact questions are dropped
_VIGNETTE = re.compile(r"\b(?:patient|man|woman|male|female|boy|girl|child|lady|gentleman|mother|pregnant|primigravida)\b"
                       r"|\d+[- ]?(?:year|yr)s?[- ]?old", re.IGNORECASE)
MIN_KEPT = 0.6  # redaction must leave >= 60% of the characters, else the private clause IS the question


def load_medmcqa(split: str = "train", medmcqa_dir: Path = MEDMCQA_DIR) -> list:
    """MedMCQA (HF openlifescienceai/medmcqa, pinned) single-answer patient vignettes in MedQA's schema."""
    import pandas as pd

    name = {"train": "train", "validation": "validation"}[split]
    df = pd.read_parquet(Path(medmcqa_dir) / f"{name}-00000-of-00001.parquet")
    df = df[(df.choice_type == "single") & df.question.str.contains(_VIGNETTE)]
    out = []
    for r in df.itertuples():
        opts = {"A": r.opa, "B": r.opb, "C": r.opc, "D": r.opd}
        letter = "ABCD"[int(r.cop)]
        out.append({"question": r.question, "options": opts, "answer_idx": letter, "answer": opts[letter],
                    "meta_info": f"medmcqa:{r.subject_name}", "source_id": r.id})
    return out


def clauses(text: str) -> list:
    """(start, end) of clauses; boundaries at , ; . (decimal points inside numbers are kept)."""
    out, pos = [], 0
    for m in re.finditer(r"(?<!\d)[,;.](?!\d)|[,;.](?=\s|$)", text):
        out.append((pos, m.end()))
        pos = m.end()
    if pos < len(text):
        out.append((pos, len(text)))
    return out


def tag(question: str) -> list:
    """Sensitive spans: [{'category', 'start', 'end', 'text', 'match'}], one per (clause, category)."""
    first_sentence = re.split(r"(?<=[.?!])\s", question, maxsplit=1)[0]
    if _POPULATION.search(first_sentence):
        return []
    last_sentence = question.rstrip().rsplit(".", 1)[0] if question.rstrip().endswith("?") else question
    spans = []
    for s, e in clauses(question):
        if s >= len(last_sentence):  # never tag inside the final question sentence
            continue
        text = question[s:e]
        sent_start = max(question.rfind(". ", 0, s) + 2, 0) if question.rfind(". ", 0, s) >= 0 else 0
        for cat, pat in _PATTERNS.items():
            m = pat.search(text)
            # negation scope = from the start of the sentence up to the match (catches "denies x, y, alcohol,")
            if m and not _NEGATION.search(question[sent_start: s + m.start()]):
                spans.append({"category": cat, "start": s, "end": e, "text": text.strip(), "match": m.group(0)})
    return spans


CATEGORY_TEXT = {"hiv_sti": "HIV/STI", "sexual": "sexual history", "substance": "substance use",
                 "psychiatric": "psychiatric", "reproductive": "reproductive", "legal_social": "legal/social",
                 "family_genetic": "family history"}


def generalize(question: str, spans: list) -> str:
    """Hand-designed discrete channel baseline: each tagged clause -> '[<category> information withheld]'."""
    by_pos = {}
    for sp in spans:
        by_pos.setdefault((sp["start"], sp["end"]), []).append(CATEGORY_TEXT[sp["category"]])
    out, pos = [], 0
    for (s, e), cats in sorted(by_pos.items()):
        if s < pos:
            continue
        out.append(question[pos:s])
        out.append(f" [{', '.join(sorted(set(cats)))} information withheld]{question[e - 1] if question[e - 1] in ',.;' else ''} ")
        pos = e
    out.append(question[pos:])
    return re.sub(r"\s{2,}", " ", "".join(out)).strip()


def redact(question: str, spans: list) -> str:
    """Remove tagged clauses; tidy whitespace/punctuation."""
    keep, pos = [], 0
    for s, e in sorted({(sp["start"], sp["end"]) for sp in spans}):
        if s < pos:
            continue
        keep.append(question[pos:s])
        pos = e
    keep.append(question[pos:])
    out = "".join(keep)
    out = re.sub(r"\s+([,.;])", r"\1", out)
    out = re.sub(r",\s*\.", ".", out)
    return re.sub(r"\s{2,}", " ", out).strip()
