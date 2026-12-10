"""LatentVault v1 channel (privacy_llm/latent/lv.py) on a tiny random Llama, CPU only.
Run:  python -m unittest discover -s tests -v"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class Channel(unittest.TestCase):
    def setUp(self):
        from privacy_llm.latent import lv
        self.lv = lv
        torch.manual_seed(0)

    def test_projection_is_orthogonal_projector_when_gate_open(self):
        P = self.lv.TaskProjection(16, 4, 2)
        with torch.no_grad():
            P.gate.weight.fill_(50.0)  # sigmoid -> 1
        z = torch.randn(5, 16)
        once, twice = P(z, torch.zeros(5, dtype=torch.long)), None
        twice = P(once, torch.zeros(5, dtype=torch.long))
        torch.testing.assert_close(once, twice, atol=1e-5, rtol=1e-5)  # idempotent

    def test_rr_keep_rate(self):
        g = torch.Generator().manual_seed(0)
        idx = torch.zeros(200000, dtype=torch.long)
        out = self.lv.kary_rr(idx, K=4, eps=1.0, generator=g)
        expected = math.e / (math.e + 3)
        self.assertAlmostEqual((out == 0).float().mean().item(), expected, delta=0.01)
        self.assertTrue(((out >= 0) & (out < 4)).all())

    def test_soft_conditional_entropy(self):
        # code determined by group -> 0 bits; uniform within group -> log2 K bits
        probs = torch.eye(4)[torch.tensor([0, 0, 1, 1])]
        self.assertAlmostEqual(self.lv.soft_conditional_entropy(probs, torch.tensor([0, 0, 1, 1])).item(), 0.0, places=5)
        probs = torch.full((8, 4), 0.25)
        self.assertAlmostEqual(self.lv.soft_conditional_entropy(probs, torch.zeros(8, dtype=torch.long)).item(), 2.0, places=5)

    def test_end_to_end_gradients_reach_client_only(self):
        cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
        lm = LlamaForCausalLM(cfg)
        for p in lm.parameters():
            p.requires_grad_(False)
        model = self.lv.LatentVault(d_in=16, r=8, n_tasks=2, K=4, m=2, d_model=32)
        model.train()
        z = torch.randn(6, 16)
        task = torch.tensor([0, 0, 0, 1, 1, 1])
        ids = torch.randint(0, 64, (6, 10))
        loss, logs = model.loss(lm, z, task, ids, torch.ones_like(ids), ids.clone(),
                                authorized=torch.tensor([0, 1, 0, 1, 0, 1]), lam=0.5)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in lm.parameters()))
        self.assertIsNotNone(model.inject.table.grad)
        self.assertIsNotNone(model.vq.codes.grad)
        self.assertGreaterEqual(logs["H_soft_bits"], 0.0)
        model.eval()
        _, _, index = model.client(z, task, rr_eps=1.0)
        self.assertEqual(index.shape, (6,))


if __name__ == "__main__":
    unittest.main()
