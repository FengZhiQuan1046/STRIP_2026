"""INT8+ storage, folded calibration, no-pruning pipeline and kernel regressions."""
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
import methods.stripv10.stripv10_runtime as runtime
from methods.stripv10.stripv10_packed import PackedEmbedding, PackedLinear, pack, quantize, reference_linear, unpack


class StripV10Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(25252)

    def test_all_int16_words_and_odd_shapes(self):
        words = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(-1, 1)
        q = unpack(words, len(words), 2, 1)
        self.assertTrue(torch.equal(pack(q, 1), words))
        self.assertEqual(set(q.flatten().tolist()), set(range(-128, 128)))
        for axis in (0, 1):
            q = torch.randint(-127, 128, (13, 17), dtype=torch.int8)
            self.assertTrue(torch.equal(unpack(pack(q, axis), *q.shape, axis), q))

    def test_quantization_bound_and_input_gradients(self):
        weight = torch.randn(33, 65)
        weight[0].zero_()
        q, scale = quantize(weight)
        self.assertTrue(torch.isfinite(scale).all())
        self.assertTrue(torch.all((q.float() * scale[:, None] - weight).abs() <= scale[:, None] / 2 + 1e-6))
        for axis in (0, 1):
            layer = PackedLinear(q, scale, axis)
            x = torch.randn(3, 65, requires_grad=True)
            actual = layer(x)
            expected = reference_linear(x, q, scale, None)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                                       torch.autograd.grad(expected.sum(), x)[0])
            self.assertEqual(sum(p.numel() for p in layer.parameters()), 0)

    def test_embedding_gather_and_tied_storage(self):
        embedding = nn.Embedding(137, 65).to(torch.bfloat16)
        packed = PackedEmbedding(embedding)
        ids = torch.tensor([[3, 5, 3]])
        q, scale = quantize(embedding.weight)
        expected = F.embedding(ids, (q.float() * scale[:, None]).to(torch.bfloat16))
        torch.testing.assert_close(packed(ids), expected, rtol=0, atol=0)
        head = packed.tied_linear('reference')
        model = nn.ModuleDict(dict(embedding=packed, head=head))
        self.assertIs(head.words, packed.words)
        self.assertEqual(runtime.weight_footprint(model)['stored_weight_bytes'],
                         packed.words.numel() * 2 + packed.scale.numel() * 4)
        x = torch.randn(2, 65).to(torch.bfloat16)
        torch.testing.assert_close(head(x), reference_linear(x, q, scale, None), rtol=0, atol=0)

    def run_pipeline(self, device, tied):
        config = LlamaConfig(hidden_size=32, intermediate_size=65, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
                             pad_token_id=0, tie_word_embeddings=tied)
        config._attn_implementation = 'eager'
        model = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16)
        args = SimpleNamespace(mode='stripv10', action='train', version='test', time=0,
                               lora_rank=32, lora_alpha=64, num_experts=8, topk=2,
                               target_modules=None, adapter_path=None, seed=25252,
                               torch_dtype='bfloat16', stripv10_backend='auto', stripv10_guide_samples=2,
                               stripv10_search_samples=2, stripv10_calibration_tokens=8, stripv10_scores_only=False)
        runtime.prepare(args)
        fisher_runtime.install(model, args)
        # Nonzero adapters ensure this checks folding, rather than a zero-B no-op.
        for module in model.modules():
            if hasattr(module, 'lora_B'):
                module.lora_B['LORA'].weight.data.normal_(std=.005)
        expected_weights = {n: runtime.folded_weight(m).clone() for n, m in model.named_modules()
                            if n.rsplit('.', 1)[-1] in (*runtime.TARGETS, 'gate_proj')}
        projection = model.model.layers[0].self_attn.q_proj
        folded = (projection.base_layer.weight.float() + projection.scaling['LORA'] *
                  (projection.lora_B['LORA'].weight.float() @ projection.lora_A['LORA'].weight.float()))
        torch.testing.assert_close(runtime.folded_weight(projection), folded, rtol=0, atol=0)
        args.stripv10_scores_only = tied
        loader = DataLoader([dict(input_ids=torch.randint(1, 128, (8,)), attention_mask=torch.ones(8, dtype=torch.long))
                             for _ in range(2)], batch_size=2)
        records = []
        logger = SimpleNamespace(info=lambda value: records.append(json.loads(value)))

        def evaluator(model, loader, device):
            for batch in loader:
                ids = batch['input_ids'].to(device)
                output = model(input_ids=ids, labels=ids, use_cache=False)
                self.assertTrue(torch.isfinite(output.loss))
            return dict(accuracy=.5, samples=2), ([], None)

        before = runtime.weight_footprint(model)['stored_weight_bytes']
        with tempfile.TemporaryDirectory() as directory:
            args.output_dir = directory
            with patch('torch.linalg.svd', side_effect=AssertionError('Pruning must never run')):
                runtime.run(model, loader, loader, args, logger, search_loader=loader,
                            evaluator=evaluator, generation=True)
            metrics = json.loads((Path(directory) / 'stripv10_metrics.json').read_text())
            self.assertEqual((Path(directory) / 'predictions.json').exists(), not args.stripv10_scores_only)
        clips = {row['layer']: row['clip'] for row in metrics['attention_clips']}
        for row in metrics['calibration']:
            clips.update({f"{row['block']}.{kind}_proj": row[f'{kind}_clip'] for kind in ('gate', 'up', 'down')})
        for name, weight in expected_weights.items():
            if name.rsplit('.', 1)[-1] in runtime.ATTENTION:
                weight = weight.to(torch.bfloat16)
            q, scale = quantize(weight, clips[name])
            packed = model.get_submodule(name)
            self.assertTrue(torch.equal(unpack(packed.words, *q.shape, packed.axis), q))
            torch.testing.assert_close(packed.scale, scale, rtol=0, atol=0)
        self.assertLess(metrics['selected']['stored_weight_bytes'], before)
        self.assertEqual(metrics['selected']['stored_weight_bytes'], runtime.weight_footprint(model)['stored_weight_bytes'])
        self.assertFalse(metrics['attention_pruning'])
        self.assertEqual(metrics['recovery_steps'], 0)
        self.assertEqual([r['phase'] for r in records if r['type'] == 'evaluation'], ['bf16_baseline', 'int8plus_final'])
        self.assertFalse(any(hasattr(m, 'lora_A') for m in model.modules()))
        for layer in model.model.layers:
            self.assertEqual(layer.mlp.up_proj.out_features, 65)
            for module in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj,
                           layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj):
                self.assertIsInstance(module, PackedLinear)
                self.assertEqual(module.words.dtype, torch.int16)
        self.assertIsInstance(model.get_input_embeddings(), PackedEmbedding)
        if tied:
            self.assertIs(model.lm_head.words, model.get_input_embeddings().words)
        with torch.no_grad():
            generated = model.generate(torch.tensor([[1, 4, 5]], device=device), max_new_tokens=2, do_sample=False)
        self.assertEqual(generated.shape[1], 5)

    def test_cpu_pipeline(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self.run_pipeline('cpu', tied)

    @patch.dict('os.environ', {'ACCELERATE_USE_CPU': 'true'})
    def test_reasoning_and_generation_training_entries(self):
        from transformers import BertTokenizerFast, LlamaForSequenceClassification
        import run_reasoning
        import run_generation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / 'model'
            base.mkdir()
            (base / 'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\nyes\nno\n')
            tokenizer = BertTokenizerFast(vocab_file=str(base / 'vocab.txt'), eos_token='[SEP]')
            tokenizer.model_input_names = ['input_ids', 'attention_mask']
            tokenizer.init_kwargs['model_input_names'] = tokenizer.model_input_names
            tokenizer.save_pretrained(base)
            config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)
            train, valid = root / 'train.jsonl', root / 'valid.jsonl'
            common = ['--mode', 'stripv10', '--model_name_or_path', str(base), '--train_file', str(train),
                      '--validation_file', str(valid), '--max_train_steps', '1', '--eval_steps', '1',
                      '--lora_rank', '16', '--lora_alpha', '64', '--skip_plot', '--max_new_tokens', '2',
                      '--stripv10_guide_samples', '1', '--stripv10_search_samples', '1',
                      '--stripv10_calibration_tokens', '8', '--stripv10_backend', 'reference',
                      '--log_dir', str(root / 'logs'), '--statistics_dir', str(root / 'stats')]
            LlamaForSequenceClassification(config).to(torch.bfloat16).save_pretrained(base)
            rows = [dict(question='hello', passage='world', answer=bool(i % 2)) for i in range(4)]
            for path in (train, valid):
                path.write_text('\n'.join(json.dumps(row) for row in rows))
            run_reasoning.main(common + ['--task_name', 'boolq', '--output_dir', str(root / 'reasoning')])
            LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
            for path, offset in ((train, 0), (valid, 10)):
                path.write_text('\n'.join(json.dumps(dict(question=f'hello {i + offset}', answer='world')) for i in range(4)))
            run_generation.main(common + ['--dataset_name', 'gsm8k', '--output_dir', str(root / 'generation')])
            for suite in ('reasoning', 'generation'):
                result = json.loads((root / suite / 'stripv10_metrics.json').read_text())
                self.assertIn('int8plus_final', result['evaluations'])
                self.assertEqual(result['activation_precision'], 'bfloat16')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_triton_small_and_large_batches(self):
        for axis in (0, 1):
            for rows in (1, 16, 17):
                weight = torch.randn(33, 65, device='cuda', dtype=torch.bfloat16)
                q, scale = quantize(weight, .99)
                bias = torch.randn(33, device='cuda', dtype=torch.bfloat16)
                layer = PackedLinear(q, scale, axis, bias, 'triton')
                x = torch.randn(rows, 65, device='cuda', dtype=torch.bfloat16)
                with torch.no_grad():
                    actual = layer(x)
                expected = reference_linear(x, q, scale, bias)
                if rows > 16:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                else:
                    # Small fused kernels apply scale after FP32 accumulation;
                    # compare to that arithmetic, which differs from BF16 W-hat.
                    fused = F.linear(x.float(), q.float()) * scale + bias.float()
                    torch.testing.assert_close(actual, fused.to(x.dtype), rtol=.01, atol=.01)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_pipeline(self):
        self.run_pipeline('cuda', True)


if __name__ == '__main__':
    unittest.main()
