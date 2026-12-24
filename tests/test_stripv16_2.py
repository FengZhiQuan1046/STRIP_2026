"""V16.2 two-term ablation: scores, V16 allocation, checkpoint recovery."""
import copy
import os
import tempfile
import unittest
from pathlib import Path

import torch

from methods.stripv14.runtime import sections
from methods.stripv15_1.deu import channel_scores as v16_mlp_scores
from methods.stripv16.attention import channel_scores as v16_attention_scores
from methods.stripv16.scoring import rescore as v16_rescore
from methods.stripv16_2.mlp import channel_scores as mlp_scores
from methods.stripv16_2.attention import channel_scores as attention_scores
from methods.stripv16_2.scoring import rescore
from methods.stripv16_2.statistics import decompose, current_statistics, original_targets
from methods.stripv16_2.allocation import make_tables, select_increment
from methods.stripv16_2.lowbit import (
    FORMAT, install_attention, protected_digest, restore_checkpoint, nonpersistent_buffers,
)
from methods.stripv16_2.runtime import ALGORITHM, Settings, compress
from run_stripv15_1 import cpu_state_dict, save_checkpoint
from tests.test_stripv16 import model, originals, explicit_deltas
from tests.test_stripv15_5 import calibration


def payload(student, **extra):
    return dict(algorithm=ALGORITHM, quantization_format=FORMAT, bits=1,
                model_config=student.config.to_dict(), state_dict=cpu_state_dict(student),
                nonpersistent_buffers=nonpersistent_buffers(student), **extra)


class V162Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    def test_mlp_preserves_v16_base_and_deu_without_reading_gradients(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = model()
            guide = calibration()
            factors = decompose(base, Path(temporary), 4)
            statistics, _ = current_statistics(base, guide, factors)
            row = statistics[0]['mlp']
            factor = torch.load(factors[0]['mlp'], weights_only=True)
            inputs = dict(mlp_x=torch.cat(row['inputs']))
            old_stats = dict(gradients=torch.cat(row['gradients']), relevance=row['relevance'])
            _, old = v16_mlp_scores(base.model.layers[0].mlp, inputs, factor, old_stats, bits=1)
            order, new = mlp_scores(base.model.layers[0].mlp, inputs, factor, dict(relevance=row['relevance']))
            self.assertEqual(set(new), {'base', 'spectral', 'score'})
            for key in ('base', 'spectral'):
                torch.testing.assert_close(new[key], old[key], rtol=0, atol=0)
            expected = old['base'] + base.config.hidden_size * old['spectral']
            torch.testing.assert_close(new['score'], expected, rtol=0, atol=0)
            self.assertGreater(float(old['direct'].max()), 0.)
            self.assertFalse(torch.equal(new['score'], old['score']))
            torch.testing.assert_close(order, torch.argsort(expected, stable=True))
            zero_stats = dict(relevance=torch.zeros_like(row['relevance']))
            _, zero = mlp_scores(base.model.layers[0].mlp, inputs, factor, zero_stats)
            torch.testing.assert_close(zero['score'], zero['base'], rtol=0, atol=0)

    def test_attention_matches_v16_and_explicit_two_term_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = model()
            guide = calibration()
            sources = originals(base)
            factors = decompose(base, Path(temporary), 4)
            attn = base.model.layers[0].self_attn
            source = sources[0]['attention']
            install_attention(attn, source, {0}, {1}, base.config)
            statistics, _ = current_statistics(base, guide, factors)
            records = statistics[0]['attn']['records']
            relevance = statistics[0]['attn']['relevance']
            factor = torch.load(factors[0]['attn'], weights_only=True)
            old = v16_attention_scores(attn, source, records, factor, relevance, base.config, batch_size=3)
            # Gradients are needed upstream for relevance, but not by the scorer.
            without_g = [{k: v for k, v in r.items() if k != 'g'} for r in records]
            calls = []
            handle = base.model.register_forward_pre_hook(lambda *args: calls.append(1))
            try:
                new = attention_scores(attn, source, without_g, factor, relevance, base.config, batch_size=3)
            finally:
                handle.remove()
            self.assertFalse(calls)
            u = factor['u'].double()
            r = relevance.double() / relevance.double().sum().clamp_min(1e-30)
            for family in ('qk', 'vo'):
                self.assertEqual(set(new[family]), {'base', 'spectral', 'score'})
                for key in ('base', 'spectral'):
                    torch.testing.assert_close(new[family][key], old[family][key], rtol=0, atol=0)
                expected = old[family]['base'] + base.config.hidden_size * old[family]['spectral']
                torch.testing.assert_close(new[family]['score'], expected, rtol=0, atol=0)
                self.assertGreater(float(old[family]['direct'].max()), 0.)
                for candidate in (2, 7, 9, 15):
                    samples = []
                    for record in records:
                        dy = explicit_deltas(attn, source, record, base.config, family, candidate)
                        samples.append(float(dy.square().sum() + base.config.hidden_size * ((dy @ u).square() * r).sum()))
                    explicit = torch.tensor(samples).mean()
                    torch.testing.assert_close(new[family]['score'][candidate], explicit, rtol=8e-4, atol=3e-7)

    def test_shared_rescore_changes_only_score_term_and_preserves_uniform_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = model()
            guide = calibration()
            sources = originals(base)
            factors = decompose(base, Path(temporary), 4)
            old, old_meta = v16_rescore(base, sources, guide, factors, score_batch=3)
            new, meta = rescore(base, sources, guide, factors, score_batch=3)
            self.assertEqual(meta['model_forward_calls'], 2 * guide.fit_count)
            self.assertEqual(meta['model_backward_calls'], guide.fit_count)
            self.assertEqual(meta['gradient_sha256'], old_meta['gradient_sha256'])
            self.assertEqual(meta['normalization']['mu_gradient'], 0.)
            self.assertEqual(meta['normalization']['lambda_deu'], 1.)
            self.assertEqual(meta['normalization']['method'], 'v16_2_output_deu_two_term')
            for old_row, new_row in zip(old, new):
                for family in ('mlp', 'qk', 'vo'):
                    self.assertNotIn('direct', new_row[family])
                    for key in ('base', 'spectral', 'relevance'):
                        torch.testing.assert_close(old_row[family][key], new_row[family][key], rtol=0, atol=0)
            before = sections(base)['total_bytes']
            tables = make_tables(sources, base.config, before)
            masks = [{f: set() for f in ('mlp', 'qk', 'vo')} for _ in sources]
            old_masks, old_selection, _ = select_increment(old, masks, tables, before, .3, tolerance=.08)
            new_masks, new_selection, _ = select_increment(new, masks, tables, before, .3, tolerance=.08)
            self.assertEqual(old_selection, new_selection)
            for family in ('mlp', 'qk', 'vo'):
                self.assertEqual([len(row[family]) for row in old_masks], [len(row[family]) for row in new_masks])

    def test_two_round_budget_checkpoint_and_interrupted_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = model()
            guide = calibration()
            factors = decompose(base, root / 'svd', 4)
            teacher = original_targets(base, guide)
            settings = Settings(.3, rounds=2, tolerance=.08, score_batch=3)
            protected = protected_digest(base)
            student = copy.deepcopy(base)
            records = []
            def inspect_scores(number, scores, metadata, scan):
                records.append(metadata)
                for row in scores:
                    for family in ('mlp', 'qk', 'vo'):
                        self.assertNotIn('direct', row[family])
                        torch.testing.assert_close(row[family]['score'], row[family]['base'] + base.config.hidden_size * row[family]['spectral'], rtol=0, atol=0)
            result = compress(student, guide, factors, teacher, settings, save_scores=inspect_scores)
            self.assertEqual(result['algorithm'], ALGORITHM)
            self.assertTrue(.3 <= result['actual_savings'] <= .38)
            self.assertEqual(protected_digest(student), protected)
            self.assertEqual(result['extra_attention_model_passes'], 0)
            self.assertEqual(len(records), 2)
            self.assertNotEqual(records[0]['gradient_sha256'], records[1]['gradient_sha256'])
            for row in result['rounds']:
                self.assertEqual(row['model_forward_calls'], 2 * guide.fit_count)
                self.assertEqual(row['model_backward_calls'], guide.fit_count)
                self.assertEqual(row['normalization']['mu_gradient'], 0.)
            latest = root / 'latest.pt'
            fingerprints = dict(fixture='v16.2')
            def pause(number, current, record, state):
                save_checkpoint(latest, payload(current, source_fingerprints=fingerprints, v16_2_state=state))
                raise InterruptedError('simulated pause')
            with self.assertRaises(InterruptedError):
                compress(copy.deepcopy(base), guide, factors, teacher, settings, save_round=pause)
            resumed = copy.deepcopy(base)
            recovered = compress(resumed, guide, factors, teacher, settings, resume_checkpoint=latest, expected_fingerprints=fingerprints)
            self.assertEqual(result['memberships'], recovered['memberships'])
            ids = guide.records[0][0]
            torch.testing.assert_close(student(ids).logits, resumed(ids).logits, rtol=0, atol=0)
            final = root / 'model.pt'
            save_checkpoint(final, payload(student))
            reloaded = restore_checkpoint(final)
            torch.testing.assert_close(student(ids).logits, reloaded(ids).logits, rtol=0, atol=0)
            self.assertEqual(reloaded.model.rotary_emb.inv_freq.dtype, torch.float32)
            wrong = payload(student)
            wrong['algorithm'] = 'v16_currentstate_mlp_qkvo_binary_shared_pass_uniform_v1'
            save_checkpoint(final, wrong)
            with self.assertRaisesRegex(ValueError, 'V16.2'):
                restore_checkpoint(final)

    @unittest.skipUnless(os.environ.get('RUN_V16_2_CUDA_TEST') == '1' and torch.cuda.is_available(), 'Explicit CUDA test')
    def test_cuda_shared_pass_packed_attention_and_reload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = model(True).cuda()
            guide = calibration()
            factors = decompose(base, root / 'svd', 4)
            teacher = original_targets(base, guide)
            protected = protected_digest(base)
            result = compress(base, guide, factors, teacher, Settings(.3, rounds=2, tolerance=.08, score_batch=3))
            self.assertEqual(protected_digest(base), protected)
            self.assertEqual(result['importance_refreshes'], 2)
            self.assertEqual(result['rounds'][-1]['normalization']['mu_gradient'], 0.)
            ids = guide.records[0][0].cuda()
            with torch.no_grad():
                expected = base(ids).logits
            path = root / 'model.pt'
            save_checkpoint(path, payload(base))
            reloaded = restore_checkpoint(path, 'cuda')
            with torch.no_grad():
                observed = reloaded(ids).logits
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
