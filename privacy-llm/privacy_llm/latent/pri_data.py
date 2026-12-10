"""The three PrivacyRestore datasets (Zeng et al., ACL 2025) in one schema.

Data: external/privacyrestore/Datasets (git clone of ZeroNLP/PrivacyRestore at UPSTREAM_COMMIT).
The repo's evidences_list.pkl files are never unpickled (untrusted pickle); span vocabularies are
rebuilt from the JSON records.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "external" / "privacyrestore" / "Datasets"
UPSTREAM_COMMIT = "099ee0860f684672928baf1207865e57dc4716f0"
SPLIT_FILES = {"train": "train_finetune.json", "dev": "dev.json", "test": "test.json"}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    folder: str
    span_key: str
    answer_key: str


SPECS = {
    "ddxplus": DatasetSpec("Pri-DDXPlus", "Pri-DDXPlus_dataset", "restore_symptoms", "correct_answer"),
    "nlice": DatasetSpec("Pri-NLICE", "Pri-NLICE_dataset", "restore_evidences", "correct_answer"),
    "slja": DatasetSpec("Pri-SLJA", "Pri-SLJA_dataset", "restore_evidences", "answer"),
}


@dataclass(frozen=True)
class Record:
    uid: str
    dataset: str
    split: str
    question: str            # full query (question_init)
    redacted: str            # query with private spans removed (question_mask) = what the cloud sees
    spans: tuple             # private span types removed from the query (the secret S)
    kept: tuple              # evidence left in the redacted query
    answer: str              # authorized output A in the original task
    options: tuple           # 4 multiple-choice options
    age: int | None = None
    sex: str | None = None


def read_json_or_lines(path: Path) -> list:
    txt = Path(path).read_text()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return [json.loads(line) for line in txt.splitlines() if line.strip()]


def _options(x: dict) -> tuple:
    o = x["options"]
    return tuple(str(v) for v in (o.values() if isinstance(o, dict) else o))


def _kept(dataset: str, x: dict, spans: tuple) -> tuple:
    if dataset == "ddxplus":
        return tuple(x.get("symptoms_remain", [])) + tuple(x.get("antecedents_remain", []))
    if dataset == "slja":
        return tuple(x.get("keep_evidences", []))
    removed = set(spans)
    return tuple(s for s in x.get("symptoms", []) if isinstance(s, str) and s not in removed)


def load(dataset: str, split: str, data_dir: Path = DATA_DIR) -> list:
    spec = SPECS[dataset]
    rows = read_json_or_lines(Path(data_dir) / spec.folder / SPLIT_FILES[split])
    out = []
    for i, x in enumerate(rows):
        spans = tuple(dict.fromkeys(x[spec.span_key]))  # dedupe, keep order
        age = x.get("age")
        out.append(Record(
            uid=f"{dataset}-{split}-{i}", dataset=dataset, split=split,
            question=x["question_init"], redacted=x["question_mask"], spans=spans,
            kept=_kept(dataset, x, spans), answer=str(x[spec.answer_key]), options=_options(x),
            age=int(age) if age is not None else None, sex=x.get("sex"),
        ))
    return out


def span_vocab(*record_lists) -> list:
    return sorted({s for records in record_lists for r in records for s in r.spans})


def multi_hot(records: list, vocab: list) -> np.ndarray:
    idx = {s: i for i, s in enumerate(vocab)}
    y = np.zeros((len(records), len(vocab)), dtype=np.int8)
    for row, r in enumerate(records):
        for s in r.spans:
            if s in idx:
                y[row, idx[s]] = 1
    return y


def signature(r: Record) -> tuple:
    """Template-level identity used for de-duplicated splits: (private span set, answer)."""
    return frozenset(r.spans), r.answer


def answer_in_redacted(r: Record) -> bool:
    return r.answer.lower() in r.redacted.lower()
