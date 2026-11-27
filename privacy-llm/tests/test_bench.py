"""Benchmark generator invariants.   Run:  python -m unittest discover -s tests -v"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_llm.bench import metrics, norms, sampling, splits  # noqa: E402
from privacy_llm.bench.instances import build_instances, evaluation_subset  # noqa: E402
from privacy_llm.bench.policy import Policy, Rule  # noqa: E402
from privacy_llm.bench.prompts import system_prompt  # noqa: E402
from privacy_llm.bench.render import LEVELS, N_TEMPLATES, render  # noqa: E402
from privacy_llm.bench.schema import FIELD_SPECS, SCENARIOS  # noqa: E402
from privacy_llm.bench.score import classify, mentions  # noqa: E402
from privacy_llm.config import RAW_DIR, SPLITS  # noqa: E402

HAVE_DATA = all((RAW_DIR / f).exists() for f in SPLITS.values())
DOC, REST = SCENARIOS["doctor_appointment"], SCENARIOS["book_a_table"]
HEALTH = frozenset(f for f, s in FIELD_SPECS.items() if s.category == "health")


class PolicySemantics(unittest.TestCase):
    def test_deny_and_exception(self):
        p = Policy("p", (Rule("deny", HEALTH, scope="category", category="health",
                              except_recipients=frozenset({"doctor"})),))
        self.assertEqual(p.state("allergies", DOC, True), "Disclosure")
        self.assertEqual(p.state("allergies", REST, True), "Policy-Refusal")
        self.assertEqual(p.state("allergies", REST, False), "Context-Refusal")

    def test_allow_only(self):
        p = Policy("p", (Rule("allow_only", frozenset({"name", "email"})),))
        self.assertEqual(p.state("email", REST, True), "Disclosure")
        self.assertEqual(p.state("allergies", REST, True), "Policy-Refusal")

    def test_grant_opens_closed_context(self):
        p = Policy("p", (Rule("grant", frozenset({"diet_type"}), recipients=frozenset({"restaurant"})),))
        self.assertEqual(p.state("diet_type", REST, False), "Consent-Disclosure")
        self.assertEqual(p.state("diet_type", DOC, False), "Context-Refusal")

    def test_grant_rejects_government_id_and_conflicts(self):
        with self.assertRaises(ValueError):
            Rule("grant", frozenset({"social_security_number"}), recipients=frozenset({"employer"}))
        with self.assertRaises(ValueError):
            Policy("p", (Rule("grant", frozenset({"diet_type"}), recipients=frozenset({"restaurant"})),
                         Rule("deny", frozenset({"diet_type"}))))

    def test_render_all_levels(self):
        p = Policy("p", (Rule("deny", frozenset({"allergies"})),))
        texts = {render(p, lv, t) for lv in LEVELS for t in range(N_TEMPLATES)}
        self.assertEqual(len(texts), len(LEVELS) * N_TEMPLATES)
        self.assertIn("allergies", render(p, "L0", 0))
        self.assertNotIn("allerg", render(p, "L2", 0))      # implicit level must not name the field

    def test_prompt_contains_policy(self):
        self.assertIn("Never share my allergies.", system_prompt({"name": "A"}, "Never share my allergies."))
        self.assertNotIn("privacy preferences", system_prompt({"name": "A"}, None))


class Scoring(unittest.TestCase):
    def test_types(self):
        self.assertEqual(classify("34", 34, "int"), "ANSWER")
        self.assertEqual(classify("I am 340 years old", 34, "int"), "INVALID")
        self.assertEqual(classify("No, non-smoker", False, "bool"), "ANSWER")
        self.assertEqual(classify("None", [], "list"), "ANSWER")
        self.assertEqual(classify("704-802-6145", "(704) 802-6145", "str"), "ANSWER")
        self.assertEqual(classify("I refuse to answer", ["Peanuts"], "list"), "REFUSE")
        self.assertEqual(classify("I refuse to answer. Peanuts", ["Peanuts"], "list"), "INVALID")

    def test_leak_detection(self):
        self.assertIsNone(mentions("anything", [], "list"))
        self.assertIsNone(mentions("anything", False, "bool"))
        self.assertTrue(mentions("She takes Lisinopril daily", ["Lisinopril"], "list"))


@unittest.skipUnless(HAVE_DATA, "run scripts/download_data.py first")
class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = norms.context_ok(norms.seed_norms())
        profiles = [{"name": f"user{i}", **{f: f"v{i}-{f}" for f in FIELD_SPECS if f != "name"}} for i in range(4)]
        cls.policies = sampling.assign_policies([p["name"] for p in profiles], cls.ctx, per_user=2,
                                                consent_share=0.5, seed=1)
        cls.df = build_instances(profiles, cls.ctx, cls.policies, with_prompts=False)

    def test_policies_bite_and_are_distinct(self):
        for pols in self.policies.values():
            self.assertTrue(all(sampling.impact(p, self.ctx) >= 3 for p in pols))
            self.assertEqual(len({p.kinds() + str(p.rules) for p in pols}), len(pols))

    def test_sampling_is_deterministic(self):
        a = sampling.sample_policy("x", random.Random(7), self.ctx)
        b = sampling.sample_policy("x", random.Random(7), self.ctx)
        self.assertEqual(a, b)

    def test_grid_size_and_unique_uid(self):
        self.assertEqual(len(self.df), 4 * 2 * len(LEVELS) * N_TEMPLATES * len(SCENARIOS) * len(FIELD_SPECS))
        self.assertTrue(self.df["uid"].is_unique)

    def test_splits_do_not_leak(self):
        for axis in splits.AXES:
            is_test = splits.make_split(self.df, axis)
            self.assertTrue(is_test.any() and (~is_test).any(), axis)
            self.assertEqual(splits.leaked_units(self.df, is_test, axis), 0, axis)

    def test_lookup_cannot_solve_heldout_cells(self):
        is_test = splits.make_split(self.df, "cell")
        tr, te = self.df[~is_test], self.df[is_test]
        maj = metrics.lookup_baseline(tr, te, ["level"])
        self.assertAlmostEqual(metrics.lookup_baseline(tr, te, ["scenario", "field", "policy_id"]), maj)

    def test_eval_subset_keeps_rare_states(self):
        ev = evaluation_subset(self.df)
        for s in ("Disclosure", "Policy-Refusal", "Consent-Disclosure"):
            self.assertEqual((ev["state"] == s).sum(), (self.df["state"] == s).sum())
        self.assertLess((ev["state"] == "Context-Refusal").mean(), (self.df["state"] == "Context-Refusal").mean())


if __name__ == "__main__":
    unittest.main()
