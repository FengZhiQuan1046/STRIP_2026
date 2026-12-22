"""Affine binary scores, stored offsets, exact budgets and current-state recovery."""
import copy
import io
import os
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from core.lowbit import PackedLowBitLinear
from core.lowbit_affine import PackedAffineBinaryLinear, packed_affine_binary_bytes
from methods.stripv11.stripv11_layers import tensor_bytes
from methods.stripv15_5.autograd import packed_input_gradients
from methods.affine_binary.lowbit import MixedAffineBinaryMLP, FORMAT, savings_table, restore_checkpoint
from methods.affine_binary.runtime import Settings, compress, nonpersistent_buffers
from methods.affine_binary.scoring import decompose, original_targets, current_statistics
from methods.affine_binary.scores import channel_scores
from tests.test_stripv15_5 import calibration, native_model


class AffineBinaryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(23)

    def test_group_bias_scale_padding_and_persistence(self):
        weight = (torch.randn(7, 129) + .7).bfloat16()
        module = PackedAffineBinaryLinear(weight)
        expected = torch.empty_like(weight, dtype=torch.float32)
        for i in range(7):
            for start in range(0, 129, 64):
                values = weight[i, start:start + 64].float()
                offset = values.mean(); scale = (values - offset).abs().mean(); group = start // 64
                torch.testing.assert_close(module.offsets[i, group], offset)
                torch.testing.assert_close(module.scales[i, group], scale)
                expected[i, start:start + 64] = offset + scale * torch.where(values >= offset, 1., -1.)
        torch.testing.assert_close(module.weight(), expected)
        self.assertEqual(module.offsets.dtype, torch.float32)
        self.assertEqual(module.scales.dtype, torch.float32)
        self.assertEqual(module.packed.dtype, torch.uint8)
        self.assertEqual(module.storage_bytes(), packed_affine_binary_bytes(7, 129))
        self.assertEqual(module.storage_bytes(), 7 * 3 * 16)
        self.assertEqual(len(list(module.parameters())), 0)
        saved = io.BytesIO(); torch.save(module.state_dict(), saved); saved.seek(0)
        restored = PackedAffineBinaryLinear(torch.zeros_like(weight))
        restored.load_state_dict(torch.load(saved, weights_only=True), strict=True)
        torch.testing.assert_close(restored.weight(), module.weight(), rtol=0, atol=0)

    def test_shifted_and_constant_groups(self):
        weight = torch.cat((torch.full((2, 32), 2.), torch.full((2, 32), 6.)), dim=1).bfloat16()
        affine = PackedAffineBinaryLinear(weight)
        symmetric = PackedLowBitLinear(weight, 1)
        torch.testing.assert_close(affine.weight(), weight.float(), rtol=0, atol=0)
        self.assertGreater(float((symmetric.weight() - weight.float()).square().mean()), 0)
        constant = PackedAffineBinaryLinear(torch.full((3, 65), -2., dtype=torch.bfloat16))
        torch.testing.assert_close(constant.weight(), torch.full((3, 65), -2.), rtol=0, atol=0)

    def test_mlp_byte_boundaries_and_frozen_gradient(self):
        source = native_model().model.layers[0].mlp
        table = savings_table(source)
        original = copy.deepcopy(source.state_dict())
        for count in (0, 1, 63, 64, 65, 127, 128):
            module = MixedAffineBinaryMLP(source, list(range(count)))
            self.assertEqual(tensor_bytes(source) - tensor_bytes(module), table[count] - 4 * count)
            x = torch.randn(3, 32).bfloat16().requires_grad_()
            with packed_input_gradients(module):
                out = module(x); out.float().square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            clone = MixedAffineBinaryMLP(source, list(range(count)))
            clone.load_state_dict(module.state_dict(), strict=True)
            torch.testing.assert_close(clone(x.detach()), out.detach(), rtol=0, atol=0)
        for key, value in original.items():
            torch.testing.assert_close(source.state_dict()[key], value, rtol=0, atol=0)

    def test_score_matches_explicit_affine_perturbations(self):
        source = native_model().model.layers[0].mlp
        x = torch.randn(4, 32).bfloat16(); gradient = torch.randn(4, 32)
        u = torch.linalg.qr(torch.randn(32, 4))[0]; r = torch.tensor([1., 2., 3., 4.]); r = r / r.sum()
        _, actual = channel_scores(source, dict(mlp_x=x), dict(u=u), dict(gradients=gradient, relevance=r))
        z = (source.act_fn(source.gate_proj(x)) * source.up_proj(x)).float()
        qg = PackedAffineBinaryLinear(source.gate_proj.weight).weight(x.dtype)
        qu = PackedAffineBinaryLinear(source.up_proj.weight).weight(x.dtype)
        zq = (source.act_fn(F.linear(x, qg)) * F.linear(x, qu)).float()
        d = source.down_proj.weight.float()
        dq = PackedAffineBinaryLinear(source.down_proj.weight).weight(x.dtype).float()
        expected = []
        for j in range(128):
            delta = z[:, j, None] * d[:, j] - zq[:, j, None] * dq[:, j]
            expected.append(delta.square().sum(-1).mean() + 32 * ((delta @ u).square() * r).sum(-1).mean()
                            + ((gradient * delta).sum(-1).square() / gradient.square().sum(-1)).mean())
        torch.testing.assert_close(actual['score'], torch.stack(expected), rtol=3e-4, atol=1e-7)

    def test_current_state_rounds_resume_and_strict_checkpoint(self):
        from run_stripv15_1 import save_checkpoint, cpu_state_dict
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); base = native_model(); guide = calibration()
            factors = decompose(base, root / 'svd', 4); teacher = original_targets(base, guide)
            settings = Settings(.3, rounds=2, tolerance=.05)
            protected = {key: value.clone() for key, value in base.state_dict().items() if '.mlp.' not in key}
            full = copy.deepcopy(base); result = compress(full, guide, factors, teacher, settings)
            self.assertEqual(result['quantization_format'], FORMAT)
            self.assertEqual(result['importance_refreshes'], 2)
            self.assertNotEqual(result['rounds'][0]['gradient_sha256'], result['rounds'][1]['gradient_sha256'])
            self.assertTrue(all(len(set(record['counts'])) == 1 for record in result['rounds']))
            self.assertTrue(.3 <= result['actual_savings'] <= .35)
            self.assertTrue(any(key.endswith('.offsets') for key in full.state_dict()))
            for key, value in protected.items():
                torch.testing.assert_close(full.state_dict()[key], value, rtol=0, atol=0)
            latest = root / 'latest.pt'; fingerprints = dict(fixture='v156')
            def pause(round_number, model, record, state):
                save_checkpoint(latest, dict(quantization_format=FORMAT, bits=1, model_config=model.config.to_dict(),
                                state_dict=cpu_state_dict(model), nonpersistent_buffers=nonpersistent_buffers(model),
                                source_fingerprints=fingerprints, affine_binary_state=state))
                raise InterruptedError('simulated pause')
            with self.assertRaises(InterruptedError):
                compress(copy.deepcopy(base), guide, factors, teacher, settings, save_round=pause)
            resumed = copy.deepcopy(base)
            recovered = compress(resumed, guide, factors, teacher, settings, resume_checkpoint=latest, expected_fingerprints=fingerprints)
            self.assertEqual(result['memberships'], recovered['memberships'])
            ids = guide.records[0][0]
            torch.testing.assert_close(full(ids).logits, resumed(ids).logits, rtol=0, atol=0)
            final = root / 'model.pt'
            saved = dict(quantization_format=FORMAT, bits=1, model_config=full.config.to_dict(), state_dict=cpu_state_dict(full),
                         nonpersistent_buffers=nonpersistent_buffers(full))
            save_checkpoint(final, saved)
            restored = restore_checkpoint(final)
            torch.testing.assert_close(full(ids).logits, restored(ids).logits, rtol=0, atol=0)
            self.assertEqual(restored.model.rotary_emb.inv_freq.dtype, torch.float32)
            saved.pop('quantization_format'); save_checkpoint(final, saved)
            with self.assertRaises(ValueError): restore_checkpoint(final)

    @unittest.skipUnless(os.environ.get('RUN_AFFINE_BINARY_CUDA_TEST') == '1' and torch.cuda.is_available(), 'Explicit CUDA check')
    def test_cuda_fused_affine_and_input_derivative(self):
        for dtype in (torch.bfloat16, torch.float16):
            for k in (32, 64, 65, 129):
                module = PackedAffineBinaryLinear((torch.randn(35, k, device='cuda') + .2).to(dtype))
                x = torch.randn(3, 7, k, device='cuda', dtype=dtype)
                expected = F.linear(x, module.weight(dtype))
                torch.testing.assert_close(module(x), expected, rtol=.02, atol=.08)
                x = x.detach().requires_grad_(); probe = torch.randn_like(expected)
                with packed_input_gradients(module):
                    (module(x) * probe).sum().backward()
                reference = x.detach().clone().requires_grad_()
                (F.linear(reference, module.weight(dtype)) * probe).sum().backward()
                torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)
                self.assertEqual(module(torch.empty(0, k, device='cuda', dtype=dtype)).shape, (0, 35))

    @unittest.skipUnless(os.environ.get('RUN_AFFINE_BINARY_CUDA_TEST') == '1' and torch.cuda.is_available(), 'Explicit CUDA check')
    def test_cuda_whole_model_affine_importance_refresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = native_model().cuda(); guide = calibration(); factors = decompose(model, Path(temporary), 4)
            _, before = current_statistics(model, guide, factors)
            for layer in model.model.layers:
                layer.mlp = MixedAffineBinaryMLP(layer.mlp, list(range(48)))
            with torch.no_grad(): expected = model(guide.records[0][0].cuda()).logits.cpu()
            records, after = current_statistics(model, guide, factors)
            self.assertNotEqual(before['gradient_sha256'], after['gradient_sha256'])
            self.assertTrue(all(torch.isfinite(value).all() for row in records for value in row['gradients']))
            with torch.no_grad(): observed = model(guide.records[0][0].cuda()).logits.cpu()
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
