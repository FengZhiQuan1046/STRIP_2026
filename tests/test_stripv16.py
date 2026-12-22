"""V16 shared-pass identity, analytic Attention scores, bytes and recovery."""
import copy
import tempfile
import unittest
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from methods.stripv14.runtime import sections
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_5.scoring import current_statistics as old_statistics
from methods.stripv15_5.autograd import packed_input_gradients
from methods.stripv16.lowbit import (MixedProjection, PROJECTIONS, install_attention, dense_weight,
                                    protected_digest, restore_checkpoint, FORMAT, query_coordinates)
from methods.stripv16.allocation import make_tables
from methods.stripv16.statistics import decompose, current_statistics, original_targets
from methods.stripv16.attention import rms_vjp, softmax_direction, rope, rope_transpose, channel_scores
from methods.stripv16.runtime import Settings, compress
from methods.stripv15_2.runtime import nonpersistent_buffers
from tests.test_stripv15_5 import calibration


def model(wide=False):
    cfg = Qwen3Config(vocab_size=64, hidden_size=24 if not wide else 32, intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=4 if not wide else 8,
                     num_key_value_heads=2, head_dim=8 if not wide else 16,
                     tie_word_embeddings=True)
    cfg._attn_implementation = 'sdpa'
    result = Qwen3ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)
    result.model.rotary_emb = Qwen3RotaryEmbedding(cfg)
    return result


def originals(base):
    return [dict(mlp=copy.deepcopy(layer.mlp).cpu(),
                 attention={name: copy.deepcopy(getattr(layer.self_attn, name)).cpu() for name in PROJECTIONS})
            for layer in base.model.layers]


def explicit_deltas(attention, source, record, config, family, e):
    """Small independent full-vector reference; no production scoring helpers."""
    from core.lowbit import PackedLowBitLinear
    dim = config.head_dim; repeat = config.num_attention_heads // config.num_key_value_heads
    heads, groups = config.num_attention_heads, config.num_key_value_heads
    group, coordinate = divmod(e, dim)
    ids = query_coordinates([e], config)
    x = record['x'].double(); tokens = len(x)
    q0 = record['qr'].double(); k0 = record['kr'].double().permute(1, 0, 2)
    cos, sin = record['cos'], record['sin']
    q = rope(record['qn'], cos[-1], sin[-1]).double()
    k = rope(record['kn'].permute(1, 0, 2), cos[None], sin[None]).double()
    kh = k.repeat_interleave(repeat, 0)
    v = record['v'].double().permute(1, 0, 2).repeat_interleave(repeat, 0)
    p = ((q[:, None] * kh).sum(-1) * attention.scaling + record['bias'].double()[None]).softmax(-1)
    output = dense_weight(attention.o_proj).double()
    z = record['z'].double()
    def difference(name):
        weight = source[name].weight
        return PackedLowBitLinear(weight, 1).weight(weight.dtype).double() - weight.double()
    if family == 'vo':
        delta_v = torch.zeros(tokens, groups * dim, dtype=torch.float64)
        delta_v[:, e] = x @ difference('v_proj')[e]
        dv = delta_v.reshape(tokens, groups, dim).permute(1, 0, 2).repeat_interleave(repeat, 0)
        dz = (p[:, :, None] * dv).sum(1).flatten()
        do = torch.zeros_like(output); do[:, ids] = difference('o_proj')[:, ids]
        return output @ dz + do @ (z + dz)
    dq0 = torch.zeros_like(q0).flatten(); dq0[ids] = difference('q_proj')[ids] @ x[-1]; dq0 = dq0.reshape(heads, dim)
    dk0 = torch.zeros(tokens, groups * dim, dtype=torch.float64)
    dk0[:, e] = x @ difference('k_proj')[e]; dk0 = dk0.reshape(tokens, groups, dim).permute(1, 0, 2)
    def jvp(raw, delta, norm):
        scale = (raw.square().mean(-1, keepdim=True) + norm.variance_epsilon).sqrt()
        return norm.weight.double() * (delta / scale - raw * (raw * delta).sum(-1, keepdim=True) / (dim * scale.pow(3)))
    dq = rope(jvp(q0, dq0, attention.q_norm), cos[-1].double(), sin[-1].double())
    dk = rope(jvp(k0, dk0, attention.k_norm), cos[None].double(), sin[None].double()).repeat_interleave(repeat, 0)
    dl = ((dq[:, None] * kh).sum(-1) + (q[:, None] * dk).sum(-1)) * attention.scaling
    dp = p * (dl - (p * dl).sum(-1, keepdim=True))
    dz = (dp[:, :, None] * v).sum(1).flatten()
    return output @ dz


class V16Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19); torch.set_num_threads(2)

    def test_mixed_projection_coordinate_order_and_gradient(self):
        for axis, counts in [(0, (1, 17, 35)), (1, (1, 31, 63, 64, 65))]:
            source = torch.nn.Linear(65, 35, bias=False).bfloat16()
            for count in counts:
                module = MixedProjection(source, list(range(count)), axis)
                x = torch.randn(3, 65).bfloat16().requires_grad_()
                expected = F.linear(x, module.weight(torch.bfloat16))
                torch.testing.assert_close(module(x), expected, rtol=.03, atol=.03)
                with packed_input_gradients(module):
                    module(x).float().square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertEqual(module.weight().shape, source.weight.shape)
                self.assertEqual(len(list(module.parameters())), 0)

    def test_exact_storage_geometry_and_shared_kv_boundaries(self):
        base = model(True); sources = originals(base); before = sections(base)['total_bytes']
        tables = make_tables(sources, base.config, before)
        protected = protected_digest(base)
        for index in (0, 1, 2, 62, 63, 64, 65, 68, len(tables['counts']) - 1):
            student = copy.deepcopy(base); mlp, qk, vo = map(int, tables['counts'][index])
            for i, layer in enumerate(student.model.layers):
                if mlp:
                    layer.mlp = MixedMLP151(sources[i]['mlp'], list(range(mlp)), bits=1)
                if qk or vo:
                    install_attention(layer.self_attn, sources[i]['attention'], set(range(qk)), set(range(vo)), base.config)
            self.assertEqual(sections(student)['total_bytes'], int(tables['curve'][index]))
            self.assertEqual(protected_digest(student), protected)
        ids = query_coordinates([0, base.config.head_dim, base.config.num_key_value_heads * base.config.head_dim - 1], base.config)
        self.assertEqual(len(ids), 3 * (base.config.num_attention_heads // base.config.num_key_value_heads))
        self.assertEqual(len(set(ids)), len(ids))

    def test_shared_statistics_preserve_v155_signal_and_model_pass_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = model(); guide = calibration(); factors = decompose(base, Path(temporary), 4)
            old, _ = old_statistics(base, guide, [row['mlp'] for row in factors])
            new, meta = current_statistics(base, guide, factors)
            self.assertEqual(meta['model_forward_calls'], 2 * guide.fit_count)
            self.assertEqual(meta['model_backward_calls'], guide.fit_count)
            for i, row in enumerate(new):
                torch.testing.assert_close(torch.cat(row['mlp']['gradients']), torch.cat(old[i]['gradients']), rtol=0, atol=0)
                torch.testing.assert_close(row['mlp']['relevance'], old[i]['relevance'], rtol=0, atol=0)
                factor = torch.load(factors[i]['attn'], weights_only=True)
                relevance = torch.stack([(((r['z'].float() @ factor['v']) * factor['s'])
                                          * (r['g'] @ factor['u'])).abs() for r in row['attn']['records']]).mean(0)
                torch.testing.assert_close(row['attn']['relevance'], relevance)
            for layer in base.model.layers:
                sources = {name: copy.deepcopy(getattr(layer.self_attn, name)) for name in PROJECTIONS}
                install_attention(layer.self_attn, sources, {0, 9}, {1, 8}, base.config)
                layer.mlp = MixedMLP151(layer.mlp, list(range(32)), bits=1)
            updated, next_meta = current_statistics(base, guide, factors)
            self.assertNotEqual(meta['gradient_sha256'], next_meta['gradient_sha256'])
            self.assertEqual(next_meta['model_forward_calls'], 2 * guide.fit_count)

    def test_analytic_norm_rope_and_softmax_derivatives(self):
        raw = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
        gain = torch.randn(8, dtype=torch.float64); vector = torch.randn_like(raw)
        value = gain * raw / (raw.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        expected, = torch.autograd.grad((value * vector).sum(), raw)
        torch.testing.assert_close(rms_vjp(raw.detach(), vector, gain, 1e-6), expected, rtol=1e-10, atol=1e-10)
        logits = torch.randn(3, 7, dtype=torch.float64); delta = torch.randn_like(logits); epsilon = 1e-6
        expected = ((logits + epsilon * delta).softmax(-1) - (logits - epsilon * delta).softmax(-1)) / (2 * epsilon)
        torch.testing.assert_close(softmax_direction(logits.softmax(-1), delta), expected, rtol=1e-7, atol=1e-9)
        cos = torch.randn_like(raw); sin = torch.randn_like(raw)
        torch.testing.assert_close((rope(raw, cos, sin) * vector).sum(), (raw * rope_transpose(vector, cos, sin)).sum())
        # A shared K perturbation affects both query heads. Check the complete
        # ideal RMSNorm/RoPE/softmax chain over decreasing finite changes.
        q0 = torch.randn(2, 8, dtype=torch.float64); k0 = torch.randn(5, 8, dtype=torch.float64)
        dq0 = torch.randn_like(q0); dk0 = torch.randn_like(k0); values = torch.randn_like(k0)
        gain_q = torch.randn(8, dtype=torch.float64); gain_k = torch.randn(8, dtype=torch.float64)
        angles = torch.randn(6, 4, dtype=torch.float64); angles = torch.cat((angles, angles), -1)
        c, s = angles.cos(), angles.sin()
        def norm(w, gain):
            return gain * w / (w.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        def norm_direction(w, delta, gain):
            denominator = (w.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            return gain * (delta / denominator - w * (w * delta).sum(-1, keepdim=True) / (8 * denominator.pow(3)))
        def output(epsilon):
            q = rope(norm(q0 + epsilon * dq0, gain_q), c[-1], s[-1])
            k = rope(norm(k0 + epsilon * dk0, gain_k), c[:-1], s[:-1])
            return (q @ k.T / 8**.5).softmax(-1) @ values
        q = rope(norm(q0, gain_q), c[-1], s[-1]); k = rope(norm(k0, gain_k), c[:-1], s[:-1])
        dq = rope(norm_direction(q0, dq0, gain_q), c[-1], s[-1])
        dk = rope(norm_direction(k0, dk0, gain_k), c[:-1], s[:-1])
        p = (q @ k.T / 8**.5).softmax(-1)
        derivative = softmax_direction(p, (dq @ k.T + q @ dk.T) / 8**.5) @ values
        baseline = output(0.)
        errors = [float((output(eps) - baseline - eps * derivative).norm()) for eps in (.1, .01, .001)]
        self.assertLess(errors[2], errors[0] * .002)
        self.assertLess(errors[1], errors[0] * .05)

    def test_cached_attention_score_matches_explicit_full_vector_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = model(); guide = calibration(); factors = decompose(base, Path(temporary), 4)
            source = originals(base)[0]['attention']
            install_attention(base.model.layers[0].self_attn, source, {0}, {1}, base.config)
            statistics, _ = current_statistics(base, guide, factors)
            records = statistics[0]['attn']['records']; relevance = statistics[0]['attn']['relevance']
            factor = torch.load(factors[0]['attn'], weights_only=True)
            calls = []
            handle = base.model.register_forward_pre_hook(lambda *args: calls.append(1))
            try:
                actual = channel_scores(base.model.layers[0].self_attn, source, records, factor, relevance, base.config, batch_size=3)
            finally:
                handle.remove()
            self.assertFalse(calls, 'Cached scoring added a whole-model forward')
            u = factor['u'].double(); r = relevance.double(); r = r / r.sum().clamp_min(1e-30)
            for family in ('qk', 'vo'):
                for candidate in (2, 7, 9, 15):
                    samples = []
                    for record in records:
                        dy = explicit_deltas(base.model.layers[0].self_attn, source, record, base.config, family, candidate)
                        g = record['g'].double()
                        samples.append([float(dy.square().sum()), float(((dy @ u).square() * r).sum()),
                                        float((g @ dy).square() / g.square().sum().clamp_min(1e-30))])
                    expected = torch.tensor(samples).mean(0)
                    for j, key in enumerate(('base', 'spectral', 'direct')):
                        torch.testing.assert_close(actual[family][key][candidate], expected[j], rtol=8e-4, atol=3e-7)

    def test_two_round_budget_checkpoint_and_interrupted_recovery(self):
        from run_stripv15_1 import cpu_state_dict, save_checkpoint
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); base = model(); guide = calibration()
            factors = decompose(base, root / 'svd', 4); teacher = original_targets(base, guide)
            settings = Settings(.3, rounds=2, tolerance=.08, score_batch=3)
            protected = protected_digest(base)
            student = copy.deepcopy(base)
            result = compress(student, guide, factors, teacher, settings)
            self.assertTrue(.3 <= result['actual_savings'] <= .38)
            self.assertEqual(protected_digest(student), protected)
            self.assertEqual(result['extra_attention_model_passes'], 0)
            for row in result['rounds']:
                self.assertEqual(row['model_forward_calls'], 2 * guide.fit_count)
                self.assertEqual(row['model_backward_calls'], guide.fit_count)
            latest = root / 'latest.pt'; fingerprints = dict(fixture='v16')
            def payload(current, **extra):
                return dict(quantization_format=FORMAT, bits=1, model_config=current.config.to_dict(),
                            state_dict=cpu_state_dict(current), nonpersistent_buffers=nonpersistent_buffers(current), **extra)
            def pause(number, current, record, state):
                save_checkpoint(latest, payload(current, source_fingerprints=fingerprints, v16_state=state))
                raise InterruptedError('simulated pause')
            with self.assertRaises(InterruptedError):
                compress(copy.deepcopy(base), guide, factors, teacher, settings, save_round=pause)
            resumed = copy.deepcopy(base)
            recovered = compress(resumed, guide, factors, teacher, settings, resume_checkpoint=latest, expected_fingerprints=fingerprints)
            self.assertEqual(result['memberships'], recovered['memberships'])
            ids = guide.records[0][0]
            torch.testing.assert_close(student(ids).logits, resumed(ids).logits, rtol=0, atol=0)
            final = root / 'model.pt'; save_checkpoint(final, payload(student))
            reloaded = restore_checkpoint(final)
            torch.testing.assert_close(student(ids).logits, reloaded(ids).logits, rtol=0, atol=0)
            self.assertEqual(reloaded.model.rotary_emb.inv_freq.dtype, torch.float32)

    @unittest.skipUnless(os.environ.get('RUN_V16_CUDA_TEST') == '1' and torch.cuda.is_available(), 'Explicit CUDA test')
    def test_cuda_shared_pass_packed_attention_and_reload(self):
        from run_stripv15_1 import cpu_state_dict, save_checkpoint
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); base = model(True).cuda(); guide = calibration()
            factors = decompose(base, root / 'svd', 4); teacher = original_targets(base, guide)
            protected = protected_digest(base)
            result = compress(base, guide, factors, teacher, Settings(.3, rounds=2, tolerance=.08, score_batch=3))
            self.assertEqual(protected_digest(base), protected)
            self.assertEqual(result['importance_refreshes'], 2)
            ids = guide.records[0][0].cuda()
            with torch.no_grad(): expected = base(ids).logits
            path = root / 'model.pt'
            save_checkpoint(path, dict(quantization_format=FORMAT, bits=1, model_config=base.config.to_dict(),
                            state_dict=cpu_state_dict(base), nonpersistent_buffers=nonpersistent_buffers(base)))
            reloaded = restore_checkpoint(path, 'cuda')
            with torch.no_grad(): observed = reloaded(ids).logits
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
