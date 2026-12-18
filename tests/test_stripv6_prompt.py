"""Real tiny-transformer regressions for soft prompts and native v6 pruning."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification

import core.fisher_runtime as fisher_runtime
import methods.stripv6.stripv6_prompt_runtime as prompt
from core.strip_common import collect_guide


class PromptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def setUp(self):
        torch.manual_seed(19)

    def make(self, classification=False, layers=1):
        config = LlamaConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=layers,
            num_attention_heads=2, num_key_value_heads=1, vocab_size=47, pad_token_id=0,
            bos_token_id=1, eos_token_id=46, num_labels=2)
        config._attn_implementation = 'eager'
        factory = LlamaForSequenceClassification if classification else LlamaForCausalLM
        args = SimpleNamespace(mode='stripv6_prompt', prompt_num_virtual_tokens=3,
            target_modules=None, adapter_path=None, action='train', version='test', time=0,
            stripv6_bases=['native'], stripv6_guide_samples=2, stripv6_search_samples=2,
            stripv6_verify_samples=2, stripv6_block_size=4, stripv6_align_rank=4,
            max_eval_samples=None, model_name_or_path='tiny-Llama', task_name='arcc',
            lora_rank=32, lora_alpha=64, num_experts=8, topk=2, seed=19)
        prompt.prepare(args)
        model = fisher_runtime.install(factory(config).to(self.device), args)
        return model, args

    def test_train_only_prompt_and_classifier_and_padding(self):
        for classification in (False, True):
            model, _ = self.make(classification)
            ids = torch.tensor([[2, 3, 4, 0], [5, 6, 7, 8]], device=self.device)
            mask = (ids != 0).long()
            labels = torch.tensor([0, 1], device=self.device) if classification else ids.masked_fill(mask == 0, -100)
            frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.01)
            before = model.soft_prompt.detach().clone()
            model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss.backward()
            self.assertGreater(model.soft_prompt.grad.abs().sum().item(), 0)
            self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if n in frozen))
            optimizer.step()
            self.assertFalse(torch.equal(before, model.soft_prompt))
            for n, p in model.named_parameters():
                if n in frozen:
                    self.assertTrue(torch.equal(p, frozen[n]), n)
            self.assertFalse(any('lora' in n.lower() for n, _ in model.named_parameters()))
            if classification:
                model.eval()
                batched = model(input_ids=ids, attention_mask=mask).logits[0]
                single = model(input_ids=ids[:1, :3], attention_mask=mask[:1, :3]).logits[0]
                torch.testing.assert_close(batched, single, atol=1e-6, rtol=1e-5)
            modules = prompt.projection_modules(model)
            loader = DataLoader([dict(input_ids=ids[0].cpu(), attention_mask=mask[0].cpu())], batch_size=1)
            guide = collect_guide(model, modules, loader, self.device)
            self.assertTrue(all(g[0].shape[0] == 6 for g in guide.values()))  # 3 prompt + 3 visible

    def test_generation_prefix_and_manual_greedy(self):
        model, _ = self.make()
        model.eval()
        ids = torch.tensor([[0, 2, 3], [4, 5, 6]], device=self.device)
        mask = (ids != 0).long()
        actual = model.generate(ids, attention_mask=mask, max_new_tokens=3, do_sample=False,
                                eos_token_id=None, pad_token_id=0)
        self.assertEqual(actual.shape, (2, 6))
        self.assertTrue(torch.equal(actual[:, :3], ids))
        # Independent uncached autoregressive reference; catches prefix duplication or slicing.
        expected, visible = ids, mask
        for _ in range(3):
            embeds, augmented = model.prepare_inputs(expected, visible)
            positions = augmented.long().cumsum(-1) - 1
            positions.masked_fill_(augmented == 0, 1)
            logits = model.backbone(inputs_embeds=embeds, attention_mask=augmented,
                                    position_ids=positions, use_cache=False).logits
            expected = torch.cat((expected, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
            visible = torch.cat((visible, torch.ones_like(visible[:, :1])), dim=1)
        self.assertTrue(torch.equal(actual, expected))

    def test_only_run_metadata_is_saved(self):
        from unittest.mock import patch
        _, args = self.make(True)
        with tempfile.TemporaryDirectory() as folder:
            args.output_dir = folder
            with patch('torch.save', side_effect=AssertionError('Checkpoint saving is forbidden')):
                prompt.save_run_metadata(args)
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {'run_config.json'})
            self.assertEqual(json.loads((Path(folder)/'run_config.json').read_text())['mode'], 'stripv6_prompt')

    def test_native_pruning_both_outputs_and_full_evaluation(self):
        model, args = self.make(True, layers=3)  # 18 matrices => 16 + 2 cohorts
        rows = [dict(input_ids=torch.tensor([2, 3, 4]), attention_mask=torch.ones(3, dtype=torch.long),
                     labels=torch.tensor(i % 2)) for i in range(4)]
        loader = DataLoader(rows, batch_size=2)
        with tempfile.TemporaryDirectory() as folder:
            args.output_dir = folder
            args.log_dir = folder
            logger = prompt.make_logger(args)
            original = {n: m.base_layer for n, m in prompt.projection_modules(model).items()}
            prompt.run(model, loader, loader, args, logger, search_loader=loader, verify_loader=loader)
            points = json.loads((Path(folder)/'curve_points.json').read_text())
            self.assertEqual([p['pruned_matrices'] for p in points], [0, 16, 18])
            self.assertTrue(all(p['samples'] == 4 and p['adaptation'] == 'soft_prompt' for p in points))
            rounds = json.loads((Path(folder)/'round_details.json').read_text())
            self.assertEqual([len(r['trials']) for r in rounds], [19, 19])
            for name in ('cumulative_pruning_accuracy.png', 'pruning_projection_mix.png', 'report.md',
                         'curve_points.csv', 'projection_mix.csv', 'stripv6_metrics.json', 'predictions.json'):
                self.assertTrue((Path(folder)/name).exists(), name)
            self.assertEqual(len(json.loads((Path(folder)/'predictions.json').read_text())['predictions']), 4)
            for n, m in prompt.projection_modules(model).items():
                self.assertIs(m.base_layer, original[n])

    def test_original_lora_v6_still_uses_original_branch(self):
        import methods.stripv6.stripv6_runtime as v6
        soft, args = self.make(True)
        args.mode = 'stripv6'
        args.target_modules = None
        v6.prepare(args)
        model = fisher_runtime.install(LlamaForSequenceClassification(soft.config).to(self.device), args)
        loader = DataLoader([dict(input_ids=torch.tensor([2, 3, 4]),
            attention_mask=torch.ones(3, dtype=torch.long), labels=torch.tensor(i % 2)) for i in range(4)], batch_size=2)
        with tempfile.TemporaryDirectory() as folder:
            args.output_dir = args.log_dir = folder
            v6.run(model, loader, loader, args, v6.make_logger(args), search_loader=loader, verify_loader=loader)
            points = json.loads((Path(folder)/'curve_points.json').read_text())
            self.assertTrue(all(p['adaptation'] == 'lora' for p in points))
            self.assertEqual([p['pruned_matrices'] for p in points], [0, 6])
            self.assertTrue(any(hasattr(m, 'lora_A') for m in model.modules()))

    def test_fp32_optimizer_separate_learning_rates(self):
        model, args = self.make(True)
        model.to(torch.bfloat16)
        prompt.ensure_trainable_fp32(model)
        args.learning_rate = .001
        args.prompt_head_learning_rate = .0001
        groups = prompt.optimizer_groups(model, args)
        self.assertEqual([g['lr'] for g in groups], [.001, .0001])
        self.assertTrue(all(p.dtype == torch.float32 for g in groups for p in g['params']))
        self.assertEqual(model.backbone.get_input_embeddings().weight.dtype, torch.bfloat16)

    def test_no_partial_evaluation_or_lora_basis(self):
        _, args = self.make()
        args.max_eval_samples = 2
        with self.assertRaises(ValueError):
            prompt.prepare(args)
        args.max_eval_samples = None
        args.stripv6_bases = ['lora']
        with self.assertRaises(ValueError):
            prompt.prepare(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
