"""Shared-exponent format, autograd and runner integration regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

import core.fisher_runtime as fisher_runtime
import methods.stripv9.stripv9_runtime as runtime
from methods.stripv9.stripv9_packed import PackedLinear, quantize, swap_lanes, unpack


class StripV9Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(25252)

    def test_all_words_decode_and_swap(self):
        words = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(-1, 1)
        values = unpack(words, 1, 2)
        unsigned = words.to(torch.int32) & 65535
        step = torch.exp2(((unsigned >> 12) - 7).float())
        expected_first = (unsigned & 31) * step * torch.where((unsigned & 32) != 0, -1., 1.)
        expected_second = ((unsigned >> 6) & 31) * step * torch.where((unsigned & 2048) != 0, -1., 1.)
        torch.testing.assert_close(values[:, :1], expected_first, rtol=0, atol=0)
        torch.testing.assert_close(values[:, 1:], expected_second, rtol=0, atol=0)
        torch.testing.assert_close(unpack(swap_lanes(words), 1, 2), values.flip(-1), rtol=0, atol=0)
        self.assertTrue(torch.equal(swap_lanes(swap_lanes(words)), words))
        self.assertTrue(torch.isfinite(values).all())
        self.assertEqual(values.abs().max().item(), 7936.)

    def test_rounding_bound_zero_rows_and_odd_width(self):
        weight = torch.randn(13, 17)
        weight[0].zero_()
        for axis in (0, 1):
            for clip in (1., .95):
                words, scale = quantize(weight, clip, axis)
                decoded = unpack(words, axis, weight.shape[axis])
                pairs = words.movedim(axis, -1).to(torch.int32) & 65535
                step = torch.exp2(((pairs >> 12) - 7).float())
                step = step.repeat_interleave(2, -1)[..., :weight.shape[axis]].movedim(-1, axis)
                clipped = torch.maximum(torch.minimum(weight, scale[:, None] * 7936), -scale[:, None] * 7936)
                error = (decoded * scale[:, None] - weight).abs()
                bound = (weight - clipped).abs() + .5 * scale[:, None] * step
                self.assertTrue(torch.all(error <= bound + 1e-6))
                self.assertTrue(torch.equal(decoded[0], torch.zeros_like(decoded[0])))
                self.assertEqual(words.dtype, torch.int16)
        with self.assertRaises(ValueError):
            quantize(torch.tensor([[float('nan')]]), 1., 0)
        with self.assertRaises(ValueError):
            quantize(weight, 0., 0)

    def test_gate_up_down_chain_gradients(self):
        gate = PackedLinear(nn.Linear(5, 7), 0)
        up = PackedLinear(nn.Linear(5, 7), 0)
        down = PackedLinear(nn.Linear(7, 5), 1)
        x = torch.randn(3, 5, requires_grad=True)
        gate_response = gate(x)
        result = down(F.silu(gate_response) * up(x))
        self.assertTrue(gate_response.requires_grad)
        loss = result.square().mean()
        gate_gradient = torch.autograd.grad(loss, gate_response, retain_graph=True)[0]
        self.assertGreater(gate_gradient.abs().sum().item(), 0)
        actual_gradient = torch.autograd.grad(loss, x)[0]
        def dense(layer, value):
            width = (layer.out_features, layer.in_features)[layer.axis]
            weight = unpack(layer.words, layer.axis, width) * layer.scale[:, None]
            return F.linear(value, weight, layer.bias)
        expected = dense(down, F.silu(dense(gate, x)) * dense(up, x))
        expected_gradient = torch.autograd.grad(expected.square().mean(), x)[0]
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-7)

    def check_projection(self, device, backend):
        for axis in (0, 1):
            for outputs, inputs in ((33, 65), (32, 64), (1, 1)):
                original = nn.Linear(inputs, outputs, device=device, dtype=torch.bfloat16)
                layer = PackedLinear(original, axis, .99, backend)
                x = torch.randn(2, 3, inputs, device=device, dtype=torch.bfloat16, requires_grad=True)
                values = unpack(layer.words, axis, (outputs, inputs)[axis])
                weight = (values * layer.scale[:, None]).to(x.dtype)
                dense = F.linear(x.float(), weight.float(), layer.bias.float())
                if axis == 0:
                    dense = dense.to(x.dtype)
                result = layer(x)
                torch.testing.assert_close(result, dense, rtol=.02, atol=.01)
                gradient = torch.randn_like(result)
                actual_grad = torch.autograd.grad(result, x, gradient, retain_graph=True)[0]
                expected_grad = torch.autograd.grad(dense, x, gradient)[0]
                torch.testing.assert_close(actual_grad, expected_grad, rtol=.02, atol=.02)
                with torch.no_grad():
                    deployed = layer(x)
                torch.testing.assert_close(deployed, result, rtol=.02, atol=.02)

    def test_reference_projection_gradients(self):
        self.check_projection('cpu', 'reference')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_triton_projection_and_gradients(self):
        self.check_projection('cuda', 'triton')
        # Exhaustively check Triton decoding of every possible 16-bit word.
        from methods.stripv9.stripv9_triton import packed_linear
        words = torch.arange(65536, device='cuda', dtype=torch.int32).to(torch.int16).reshape(-1, 1)
        scale = torch.ones(131072, device='cuda')
        expected = unpack(words, 0, 131072).flatten().to(torch.bfloat16)
        with torch.no_grad():
            actual = packed_linear(torch.ones(1, 1, device='cuda', dtype=torch.bfloat16), words,
                                   scale, None, 131072, 0).flatten()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def run_runtime(self, device, rank):
        config = LlamaConfig(hidden_size=32, intermediate_size=65, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
                             pad_token_id=0)
        config._attn_implementation = 'eager'
        model = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16)
        args = SimpleNamespace(mode='stripv9', action='train', version='test', time=0,
                               lora_rank=32, lora_alpha=64, num_experts=8, topk=2,
                               target_modules=list(runtime.TARGETS), adapter_path=None, seed=25252,
                               torch_dtype='bfloat16', stripv9_backend='auto', stripv9_guide_samples=2,
                               stripv9_search_samples=2, stripv9_calibration_tokens=8,
                               stripv9_no_joint_clipping=False, stripv9_recovery_rank=rank,
                               stripv9_recovery_steps=1, stripv9_recovery_lr=2e-5,
                               stripv9_reconstruction_weight=.1, gradient_accumulation_steps=1,
                               stripv9_scores_only=False)
        runtime.prepare(args)
        model = fisher_runtime.install(model, args)
        attention = {name: (module.base_layer, module.base_layer.weight.detach().clone())
                     for name, module in model.named_modules()
                     if name.rsplit('.', 1)[-1] in runtime.ATTENTION and hasattr(module, 'base_layer')}
        gate_teacher_calls = []
        original_gate = model.model.layers[0].mlp.gate_proj
        handle = original_gate.register_forward_hook(
            lambda module, inputs, output: gate_teacher_calls.append(inputs[0].ndim))
        data = []
        for _ in range(2):
            ids = torch.randint(1, 128, (8,))
            data.append(dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone()))
        loader = DataLoader(data, batch_size=1)
        records = []
        class Logger:
            stripv9_score_task = None
            def info(self, text):
                records.append(json.loads(text))
        def evaluate(model, loader, device):
            with torch.no_grad():
                for batch in loader:
                    inputs = {key: value.to(device) for key, value in batch.items()}
                    self.assertTrue(torch.isfinite(model(**inputs).loss))
            return dict(accuracy=.5, samples=2), ([], None)
        with tempfile.TemporaryDirectory() as directory, patch.object(torch.linalg, 'svd', side_effect=AssertionError('SVD')):
            args.output_dir = directory
            runtime.log_planned_compression(model, args, Logger())
            expected_bytes = records[0]['packed_ffn_dense_attention']['stored_weight_bytes']
            runtime.run(model, loader, loader, args, Logger(), search_loader=loader, fit_loader=loader,
                        evaluator=evaluate, generation=True)
            metrics = json.loads((Path(directory) / 'stripv9_metrics.json').read_text())
            self.assertEqual(metrics['selected']['ffn_precision'], 'shared_e4_s1m5_pair')
            self.assertIn('gate_clip', metrics['calibration'][0])
            self.assertEqual(metrics['selected']['stored_weight_bytes'], expected_bytes)
        handle.remove()
        self.assertIn(2, gate_teacher_calls)  # BF16 Gate used in reconstruction teacher.
        for name, (original, weight) in attention.items():
            current = model.get_submodule(name).base_layer
            self.assertIs(current, original)
            torch.testing.assert_close(current.weight, weight, rtol=0, atol=0)
        mlp = model.model.layers[0].mlp
        self.assertIsInstance(mlp.gate_proj, PackedLinear)
        self.assertIsInstance(mlp.up_proj.base_layer, PackedLinear)
        self.assertIsInstance(mlp.down_proj.base_layer, PackedLinear)
        self.assertFalse(mlp.gate_proj.words.requires_grad)
        phases = [row['phase'] for row in records if row['type'] == 'evaluation']
        self.assertEqual(phases, ['bf16_baseline', 'ffn_before_recovery', 'recovery_search',
                                  'recovery_search', 'ffn_after_recovery'])

    def test_runtime_reference_continuation_and_extra_adapter(self):
        for rank in (0, 4):
            self.run_runtime('cpu', rank)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_runtime_triton(self):
        self.run_runtime('cuda', 0)


if __name__ == '__main__':
    unittest.main()
