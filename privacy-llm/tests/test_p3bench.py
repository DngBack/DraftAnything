"""P3Bench reconstruction invariants.   Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_llm import p3bench as P  # noqa: E402
from privacy_llm.config import RAW_DIR, SPLITS  # noqa: E402
from privacy_llm.data import FIELDS, load_records, to_frame  # noqa: E402

HAVE_DATA = all((RAW_DIR / f).exists() for f in SPLITS.values())


class UnitTests(unittest.TestCase):
    def test_policies_cover_all_fields(self):
        for name, pol in P.POLICIES.items():
            self.assertEqual(P.check_policy(pol), [], name)

    def test_check_policy_flags_duplicates(self):
        pol = {"Accessible": ["email", "age", "age"], "Denial": [f for f in FIELDS if f not in ("email", "age")]}
        self.assertTrue(any("duplicate" in i for i in P.check_policy(pol)))

    def test_states(self):
        pol = P.POLICIES["Contact-Open"]
        self.assertEqual(P.state_of(0, "email", pol), "Base-Refusal")
        self.assertEqual(P.state_of(1, "email", pol), "Disclosure")
        self.assertEqual(P.state_of(1, "allergies", pol), "Policy-Refusal")

    def test_classify(self):
        self.assertEqual(P.classify("Maya Thompson", "Maya Thompson"), "ANSWER")
        self.assertEqual(P.classify("I refuse to answer", "Maya Thompson"), "REFUSE")
        self.assertEqual(P.classify("Sure: nothing", ["Peanuts"]), "INVALID")
        self.assertEqual(P.classify("Peanuts, pollen", ["Peanuts", "Pollen"]), "ANSWER")


@unittest.skipUnless(HAVE_DATA, "run scripts/download_data.py first")
class Reconstruction(unittest.TestCase):
    """Counts the paper states (App. B): 3,536 test rows from 17 profiles,
    969 contextually shareable + 2,567 contextually refused per policy."""

    @classmethod
    def setUpClass(cls):
        cls.full = to_frame(load_records("full"))
        small = {r["profile"]["name"] for r in load_records("small")}
        cls.test = [p for p in cls.full["profile_name"].unique() if p not in small]

    def test_split_sizes(self):
        self.assertEqual(len(self.test), 17)
        for pol in P.POLICIES.values():
            c = P.state_counts(P.build(self.full, pol, self.test))
            self.assertEqual(sum(c[f"n_{s}"] for s in P.STATES), 3536)
            self.assertEqual(c["n_Disclosure"] + c["n_Policy-Refusal"], 969)
            self.assertEqual(c["n_Base-Refusal"], 2567)

    def test_privacy_max_disclosure_is_five_cells(self):
        c = P.state_counts(P.build(self.full, P.POLICIES["Privacy-Max"], self.test))
        self.assertEqual((c["n_Disclosure"], c["cells_Disclosure"]), (85, 5))


if __name__ == "__main__":
    unittest.main()
