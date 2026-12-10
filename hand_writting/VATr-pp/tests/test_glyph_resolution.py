import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from models.unifont_module import UnifontModule
from research.glyph_resolution.initialization import load_shared_generator
from research.glyph_resolution.prepare import vowels


class GlyphResolutionTests(unittest.TestCase):
    def module(self, path, size, canvas=128):
        a=np.zeros((size,size),dtype=bool);a[1:3,1:3]=True
        with path.open('wb') as f:
            pickle.dump([{'idx':[ord('a')],'mat':a}],f)
        return UnifontModule(8,'a',device='cpu',glyph_path=path,glyph_canvas=canvas)

    def test_repeat_and_backward(self):
        with tempfile.TemporaryDirectory() as tmp:
            module=self.module(Path(tmp)/'glyph.pickle',16)
            self.assertEqual(tuple(module.symbols_repr.shape),(2,128*128))
            expected=np.zeros((16,16));expected[1:3,1:3]=1
            np.testing.assert_array_equal(module.symbols_repr[1].reshape(128,128),expected.repeat(8,0).repeat(8,1))
            self.assertEqual(module.symbols_repr[0].sum(),0)
            module(torch.tensor([[1]])).sum().backward()
            self.assertTrue(torch.isfinite(module.linear.weight.grad).all())

    def test_matched_reset_and_shared_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            class Model(torch.nn.Module):
                def __init__(self, module):
                    super().__init__();self.query_embed=module;self.shared=torch.nn.Linear(2,3)
            path=Path(tmp)/'glyph.pickle'
            source=Model(self.module(path,16,16))
            hashes=[]
            for size in (16,32,64,128):
                target=Model(self.module(path,size))
                stats=load_shared_generator(target,source.state_dict(),742)
                hashes.append(stats['projection_sha256'])
                self.assertEqual(stats['projection_parameters'],128*128*8+8)
                torch.testing.assert_close(target.shared.weight,source.shared.weight)
                self.assertFalse(torch.equal(target.query_embed.linear.bias,source.query_embed.linear.bias))
            self.assertEqual(len(set(hashes)),1)
            broken=dict(source.state_dict());del broken['shared.weight']
            with self.assertRaises(ValueError):load_shared_generator(target,broken,742)

    def test_inventory_and_invalid_canvas(self):
        self.assertEqual(len(set(vowels())),144)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):self.module(Path(tmp)/'glyph.pickle',32,16)

    def test_metrics_and_writer_pairing(self):
        from research.glyph_resolution.evaluate import score, paired, plain
        rows=[dict(sample_id='1',writer='w1',reference='ắđ',prediction='ăd'),
              dict(sample_id='2',writer='w2',reference='á',prediction='')]
        m=score(rows)
        self.assertEqual(m['tone_errors'],2)
        self.assertEqual(m['reference_vowels'],2)
        self.assertEqual(m['stacked_accuracy'],0)
        self.assertEqual(m['cer'],1)
        self.assertEqual(plain('Đặng'),'Dang')
        exact=[{**r,'prediction':r['reference']} for r in rows]
        comparison=paired(rows,exact,repeats=10)
        self.assertEqual(comparison['delta_b_minus_a']['cer'],-1)
        self.assertEqual(comparison['ci']['cer']['percentile_95'],[-1,-1])
        with self.assertRaises(ValueError):paired(rows,exact[:1])
        self.assertIsNone(paired(rows[:1],exact[:1])['ci'])
        inserted=score([dict(reference='a',prediction='ắa')])
        self.assertEqual(inserted['tone_errors'],1)
        self.assertEqual(inserted['per_character']['ắ']['f1'],0)

    def test_phase_seeds_isolate_image_dependent_rng(self):
        import random
        from research.glyph_resolution.initialization import seed_stream
        from train_vietnamese import seed_all
        sequences=[]
        for width in (1,17,5000):
            seed_all(742)
            for _ in range(8):random.randint(0,width)
            seed_all(seed_stream(742,4,'G_OCR'))
            sequences.append((random.random(),float(np.random.rand()),torch.rand(3)))
        for actual in sequences[1:]:
            self.assertEqual(actual[:2],sequences[0][:2])
            torch.testing.assert_close(actual[2],sequences[0][2])
        self.assertNotEqual(seed_stream(742,4,'G_OCR'),seed_stream(742,4,'D_OCR'))


class GlyphEncoderTests(unittest.TestCase):
    """Plan 261117_plan_03: CNN glyph encoder, aligned initialization, uppercase benchmark."""

    def write_glyphs(self, path, chars='ab', size=16):
        rng = np.random.default_rng(0)
        with path.open('wb') as f:
            pickle.dump([{'idx': [ord(c)], 'mat': rng.random((size, size)) > .7} for c in chars], f)
        return path

    def cnn(self, path, out=8):
        return UnifontModule(out, 'ab', device='cpu', glyph_path=path, glyph_canvas=128, projection='cnn')

    def test_cnn_unique_gather_cache_and_backward(self):
        with tempfile.TemporaryDirectory() as tmp:
            module = self.cnn(self.write_glyphs(Path(tmp)/'g.pickle'))
            query = torch.tensor([[1, 2, 2, 0], [2, 1, 0, 0]])
            out = module(query)
            self.assertEqual(tuple(out.shape), (2, 4, 8))
            table = module.embedding_table()
            torch.testing.assert_close(out, table[query])
            with torch.no_grad():
                torch.testing.assert_close(module(query), table[query].detach())
                cached = module._table_cache[1]
                with torch.no_grad():
                    next(module.parameters()).add_(1.)
                self.assertIsNot(module(query), None)
                self.assertIsNot(module._table_cache[1], cached)  # weight change invalidates the cache
            module(query).sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in module.parameters()))

    def test_cnn_seeded_reset_is_deterministic(self):
        from research.glyph_resolution.initialization import encoder_digest, reset_glyph_encoder
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_glyphs(Path(tmp)/'g.pickle')
            a, b = self.cnn(path), self.cnn(path)
            reset_glyph_encoder(a, 742); reset_glyph_encoder(b, 742)
            self.assertEqual(encoder_digest(a), encoder_digest(b))
            reset_glyph_encoder(b, 743)
            self.assertNotEqual(encoder_digest(a), encoder_digest(b))

    def test_linear_source_to_cnn_target_and_aligned_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_glyphs(Path(tmp)/'g.pickle')

            class Model(torch.nn.Module):
                def __init__(self, module):
                    super().__init__(); self.query_embed = module; self.shared = torch.nn.Linear(2, 3)
            source = Model(UnifontModule(8, 'ab', device='cpu', glyph_path=path))
            target = Model(self.cnn(path))
            aligned = {k: torch.full_like(v, .01) for k, v in target.query_embed.state_dict().items()}
            stats = load_shared_generator(target, source.state_dict(), 742, glyph_init=aligned)
            torch.testing.assert_close(target.shared.weight, source.shared.weight)
            self.assertEqual(stats['encoder'], 'cnn')
            for key, value in target.query_embed.state_dict().items():
                torch.testing.assert_close(value, aligned[key])
            broken = dict(source.state_dict()); del broken['shared.bias']
            with self.assertRaises(ValueError):
                load_shared_generator(target, broken, 742)

    def test_alignment_linear_exact_and_cnn_runs(self):
        import json
        from research.glyph_resolution.align import align
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glyphs = self.write_glyphs(tmp/'u16.pickle')
            (tmp/'manifest.json').write_text(json.dumps({'alphabet': 'ab', 'glyph_path': str(glyphs)}))
            teacher = UnifontModule(8, 'ab', device='cpu', glyph_path=glyphs)
            torch.save({'model': {'G': {f'query_embed.linear.{k}': v for k, v in teacher.linear.state_dict().items()}},
                        'alphabet': 'ab', 'step': 7}, tmp/'source.pth')
            record = align(tmp/'source.pth', tmp/'manifest.json', glyphs, 'linear', tmp/'lin.pth', device='cpu')
            self.assertTrue(record['passed'])
            self.assertEqual(record['source_step'], 7)
            record = align(tmp/'source.pth', tmp/'manifest.json', glyphs, 'cnn', tmp/'cnn.pth', steps=2, device='cpu')
            self.assertEqual(record['encoder'], 'cnn')
            self.assertIn('state_dict', torch.load(tmp/'cnn.pth', weights_only=False))

    def test_uppercase_groups_and_case_insensitive_scoring(self):
        from util.vietnamese_uppercase import CASES, char_group, score
        self.assertEqual([char_group(c) for c in 'ÉỸỄÂĐAé'], ['single_tone', 'y_i_tone', 'stacked', 'modifier', 'modifier', None, None])
        for ch in 'ỂỔẴỸẨỶ':
            self.assertGreaterEqual(sum(phrase.count(ch) for _, phrase in CASES), 4, ch)
        m = score([dict(writer=1, reference='BÉ', prediction='bé'), dict(writer=1, reference='VÕ', prediction='VÔ')])
        self.assertEqual(m['cer_case_insensitive'], .25)
        self.assertEqual(m['groups']['single_tone']['accuracy'], .5)
        self.assertEqual(m['per_char']['Õ']['top_confusions'], [('Ô', 1)])
