"""LatentVault leakage metrics, attacks and PrivacyRestore mechanism mirrors.
Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from privacy_llm.latent import leakage as L  # noqa: E402
from privacy_llm.latent import privacyrestore as PR  # noqa: E402
from privacy_llm.latent.attacks import dictionary as D  # noqa: E402
from privacy_llm.latent.pri_data import DATA_DIR  # noqa: E402

HAVE_PRI = (DATA_DIR / "Pri-DDXPlus_dataset" / "test.json").exists()


class Metrics(unittest.TestCase):
    def test_recall_at_true_k(self):
        Y = np.array([[1, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        S = np.array([[0.9, 0.1, 0.8, 0.0], [0.1, 0.2, 0.3, 0.4], [1, 1, 1, 1]])
        self.assertAlmostEqual(L.recall_at_true_k(S, Y), (0.5 + 1.0) / 2)  # row 3 skipped

    def test_conditional_entropy_deterministic_is_zero(self):
        a = np.repeat(np.arange(4), 250)
        self.assertAlmostEqual(L.conditional_entropy_bits(a * 3 + 1, a, miller_madow=False), 0.0)

    def test_conditional_entropy_uniform_four(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 2, 20000)
        z = rng.integers(0, 4, 20000)
        self.assertAlmostEqual(L.conditional_entropy_bits(z, a), 2.0, delta=0.01)

    def test_bits_gain_perfect_vs_prior(self):
        rng = np.random.default_rng(1)
        Y = rng.integers(0, 2, (5000, 3))
        gain = L.bits_gain(np.full(Y.shape, 0.5), np.where(Y == 1, 0.999, 0.001), Y)
        np.testing.assert_allclose(gain, 1.0, atol=0.02)

    def test_sum_of_gains_overcounts_joint_leakage(self):
        # two copies of one fair bit, fully revealed by Z: joint I(S;Z) = 1 bit, per-type gains = 1 + 1
        rng = np.random.default_rng(5)
        b = rng.integers(0, 2, 20000)
        Y = np.stack([b, b], axis=1)
        gains = L.bits_gain(np.full(Y.shape, 0.5), np.where(Y == 1, 0.9999, 0.0001), Y)
        self.assertAlmostEqual(gains.sum(), 2.0, delta=0.01)
        self.assertAlmostEqual(L.joint_lower_bound(gains), 1.0, delta=0.01)

    def test_count_posterior_and_unseen_key(self):
        Y = np.array([[1, 0], [1, 0], [0, 1]])
        cp = L.CountPosterior(alpha=0.0).fit(["x", "x", "y"], Y)
        np.testing.assert_allclose(cp.predict(["x"])[0], [1.0, 0.0])
        np.testing.assert_allclose(cp.predict(["z"])[0], cp.prior)

    def test_bootstrap_ci_contains_point(self):
        x = np.random.default_rng(2).normal(size=500)
        p, lo, hi = L.bootstrap_ci(lambda i: float(x[i].mean()), len(x), n_boot=200)
        self.assertLessEqual(lo, p)
        self.assertLessEqual(p, hi)


class ReleasedVsFaithfulNoise(unittest.TestCase):
    def test_released_noise_is_one_scalar(self):
        rng = np.random.default_rng(0)
        delta = rng.normal(size=(1, 7, 128))
        noisy = PR.released_noise(delta, 75, rng)
        diff = noisy - delta
        self.assertTrue(np.allclose(diff, diff.flat[0]))  # same scalar on every coordinate
        self.assertLess(abs(diff.flat[0]), 1.0)

    def test_centering_removes_released_noise(self):
        rng = np.random.default_rng(1)
        delta = rng.normal(size=(1, 1, 128))
        noisy = PR.released_noise(delta, 75, rng)
        np.testing.assert_allclose(D.center_heads(noisy), D.center_heads(delta), atol=1e-12)

    def test_faithful_noise_norm(self):
        rng = np.random.default_rng(2)
        z = np.zeros((175, 128))
        norms = [np.linalg.norm(PR.faithful_noise(z, 75, rng)) for _ in range(20)]
        self.assertAlmostEqual(np.mean(norms), 175 * 128 / 75, delta=5)


class CodebookAttack(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.T, self.H, self.dh = 60, 40, 16
        self.codebook = rng.normal(size=(self.T, self.H, self.dh))
        self.true = [3, 17, 42, 55]
        self.w = {t: float(rng.uniform(0.5, 1.5)) for t in self.true}

    def _top(self, w):
        return set(np.argsort(-w)[: len(self.true)].tolist())

    def test_global_normalized(self):
        obs = PR.meta_vector_global(self.codebook, self.w)
        self.assertEqual(self._top(D.nnls_global(obs, self.codebook)), set(self.true))

    def test_per_head_normalized(self):
        obs = PR.meta_vector_per_head(self.codebook, self.w)
        self.assertEqual(self._top(D.nnls_per_head_normalized(obs, self.codebook)), set(self.true))

    def test_per_head_with_released_noise_after_centering(self):
        rng = np.random.default_rng(4)
        obs = PR.meta_vector_per_head(self.codebook, self.w)
        noisy = np.stack([PR.released_noise(obs[h][None], 75, rng)[0] for h in range(self.H)])
        w = D.nnls_per_head_normalized(noisy, self.codebook, center=True)
        self.assertEqual(self._top(w), set(self.true))


class MedQATagger(unittest.TestCase):
    def setUp(self):
        from privacy_llm.latent import medqa
        self.M = medqa

    def cats(self, q):
        return {s["category"] for s in self.M.tag(q)}

    def test_positive_and_redaction(self):
        q = ("A 32-year-old man comes to the clinic with fever. He has been using intravenous heroin for 6 years. "
             "His temperature is 39°C. Which of the following is the most likely diagnosis?")
        self.assertEqual(self.cats(q), {"substance"})
        red = self.M.redact(q, self.M.tag(q))
        self.assertNotIn("heroin", red)
        self.assertIn("39°C", red)

    def test_negation_scope_covers_lists(self):
        q = ("A 40-year-old woman has abdominal pain. She denies tobacco, alcohol, or illicit drug use. "
             "Which of the following is the next best step?")
        self.assertEqual(self.cats(q), set())

    def test_population_vignettes_are_skipped(self):
        q = ("A group of researchers studies the prevalence of alcohol use among 200 alcoholics. "
             "Which of the following best describes the study design?")
        self.assertEqual(self.M.tag(q), [])

    def test_family_history(self):
        q = ("A 10-year-old boy is brought for evaluation. His father died of a myocardial infarction at age 45. "
             "Which of the following is the most likely cause?")
        self.assertEqual(self.cats(q), {"family_genetic"})


@unittest.skipUnless(HAVE_PRI, "needs external/privacyrestore (see README)")
class PriData(unittest.TestCase):
    def test_schema_and_vocab(self):
        from privacy_llm.latent import pri_data as P
        for ds, n_test, n_types in [("ddxplus", 1549, 149), ("nlice", 650, 64), ("slja", 654, 142)]:
            tr, te = P.load(ds, "train"), P.load(ds, "test")
            self.assertEqual(len(te), n_test)
            self.assertEqual(len(P.span_vocab(tr, P.load(ds, "dev"), te)), n_types)
            self.assertTrue(all(len(r.options) == 4 and r.answer in r.options for r in te))

    def test_ddxplus_answers_map_to_conditions(self):
        from privacy_llm.latent import ddxplus, pri_data as P
        if not (ddxplus.DDX_DIR / "release_conditions.json").exists():
            self.skipTest("needs data/raw/ddxplus")
        answers = {r.answer for r in P.load("ddxplus", "train")}
        self.assertEqual(len(answers), 49)
        self.assertTrue(all(a in ddxplus.conditions() for a in answers))


if __name__ == "__main__":
    unittest.main()
