"""Unit tests for the scoring and decoding pieces. Run: python -m pytest -q code/test_core.py"""
import math
import sys

import torch

sys.path.insert(0, "code")
from build_conditions import BM25, swap_year, top_k  # noqa: E402
from freeform_generate import PairContrast  # noqa: E402
from interventions import combine, mcnemar_p  # noqa: E402


def test_combine_alpha_zero_is_argmax_of_positive():
    pos = {"A": 0.1, "B": 0.6, "C": 0.1, "D": 0.1, "E": 0.1}
    neg = {"A": 0.05, "B": 0.9, "C": 0.02, "D": 0.02, "E": 0.01}
    assert combine(pos, neg, 0.0) == "B"


def test_combine_penalises_option_favoured_by_other_version():
    # B is slightly preferred under the target evidence but strongly preferred under the other version;
    # A is what changed between versions, so the contrast should move to A.
    pos = {"A": 0.40, "B": 0.45, "C": 0.05, "D": 0.05, "E": 0.05}
    neg = {"A": 0.05, "B": 0.85, "C": 0.04, "D": 0.04, "E": 0.02}
    assert combine(pos, neg, 1.0) == "A"


def test_combine_scores_equal_closed_form():
    pos = {"A": 0.5, "B": 0.2, "C": 0.1, "D": 0.1, "E": 0.1}
    neg = {"A": 0.25, "B": 0.25, "C": 0.2, "D": 0.2, "E": 0.1}
    a = 2.0
    s = {k: 3 * math.log(pos[k]) - 2 * math.log(neg[k]) for k in pos}
    assert combine(pos, neg, a) == max(s, key=s.get)


def test_mcnemar_symmetric_and_bounded():
    assert mcnemar_p(0, 0) == 1.0
    assert abs(mcnemar_p(3, 7) - mcnemar_p(7, 3)) < 1e-12
    assert mcnemar_p(0, 20) < 1e-5


def test_pair_contrast_forces_same_token_and_respects_plausibility():
    V = 6
    # pair 0: pos prefers 1 slightly over 2; neg strongly prefers 1 -> contrast picks 2
    pos0 = torch.log(torch.tensor([0.01, 0.45, 0.40, 0.12, 0.01, 0.01]))
    neg0 = torch.log(torch.tensor([0.01, 0.90, 0.05, 0.02, 0.01, 0.01]))
    # pair 1: token 5 has tiny pos prob but tinier neg prob -> must be excluded by plausibility (beta=0.1)
    pos1 = torch.log(torch.tensor([0.80, 0.10, 0.05, 0.03, 0.019, 0.001]))
    neg1 = torch.log(torch.tensor([0.80, 0.10, 0.05, 0.03, 0.0199, 1e-9]))
    scores = torch.stack([pos0, neg0, pos1, neg1])
    out = PairContrast(alpha=1.0, beta=0.1)(torch.zeros(4, 1, dtype=torch.long), scores)
    picks = out.argmax(dim=-1).tolist()
    assert picks[0] == picks[1] == 2
    assert picks[2] == picks[3] == 0
    assert torch.isinf(out).sum().item() == 4 * (V - 1)


def test_swap_year():
    q = "According to the ESC guideline issued in 2023, what is most appropriate?"
    assert swap_year(q, 2023, 2015) == "According to the ESC guideline issued in 2015, what is most appropriate?"
    assert "2015" in swap_year("Per the 2023 recommendations, which...", 2023, 2015)


def test_bm25_selection_is_answer_symmetric():
    paras = ["aspirin is recommended for secondary prevention",
             "statins reduce LDL cholesterol in adults",
             "beta blockers after myocardial infarction"]
    q1 = "which drug? aspirin statins"
    q2 = "which drug? statins aspirin"
    assert top_k(paras, q1, 2) == top_k(paras, q2, 2)
    assert len(BM25(paras).scores("aspirin")) == 3


def test_letter_tokens_single_and_distinct():
    from transformers import AutoTokenizer
    for name in ("Qwen/Qwen3-8B", "allenai/OLMo-2-1124-13B-Instruct", "mistralai/Mistral-Small-3.2-24B-Instruct-2506"):
        try:
            tok = AutoTokenizer.from_pretrained(name)
        except Exception:
            continue
        ids = [tok.encode(L, add_special_tokens=False) for L in "ABCDE"]
        assert all(len(i) == 1 for i in ids), (name, ids)
        assert len({i[0] for i in ids}) == 5, name
