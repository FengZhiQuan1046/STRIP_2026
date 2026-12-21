"""Check native upstream zero pruning, active GQA equivalence and recovery."""
import copy
import os
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from methods.gisp_pruning.runtime import Trajectory, projections
from core.lowbit import PackedLowBitLinear


@unittest.skipUnless(os.environ.get('RUN_GISP_CUDA_TEST') == '1' and torch.cuda.is_available(), 'Explicit CUDA test')
class GISPPruningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        config = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=10,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
        config._attn_implementation = 'sdpa'
        self.model = Qwen3ForCausalLM(config).bfloat16().cuda().eval()
        self.records = []
        for positive in (True, False, True, False):
            ids = torch.randint(1, 48, (1, 8)); labels = ids.clone(); labels[:, :5] = -100
            self.records.append((ids, labels, positive))

    def test_upstream_masks_zero_weights_and_exact_recovery(self):
        original = copy.deepcopy(self.model)
        before = {key: value.clone() for key, value in self.model.state_dict().items()}
        trajectory = Trajectory(self.model, self.records, lambda **kwargs: None)
        scores = trajectory.scores()
        vectors = []
        keys = []
        for block in ('self_attn', 'mlp'):
            for i in range(10):
                value = scores[f'{i}.{block}']['new_1st'].clone()
                if i not in range(1, 9): value.fill_(float('inf'))
                vectors.append(value); keys.append((i, block))
        values = torch.cat(vectors); values += values.min().abs()
        threshold = values.kthvalue(len(values) - int(len(values) * (1 - .2)) + 1).values
        expected = {}; offset = 0
        for key, value in zip(keys, vectors):
            expected[key] = values[offset:offset + len(value)] <= threshold
            offset += len(value)
        trajectory.prune(scores, torch.tensor(.2, device='cuda'))
        for key in expected: self.assertTrue(torch.equal(trajectory.masks[key], expected[key]))
        for i, block, name, module in projections(self.model):
            source = before[f'model.layers.{i}.{block}.{name}.weight']
            axis = 1 if name in ('down_proj', 'o_proj') else 0
            mask = trajectory.selected(i, block, name)
            if mask is None:
                torch.testing.assert_close(module.weight, source, rtol=0, atol=0)
            else:
                mask = mask.to(source.device)
                keep = (~mask).nonzero().flatten()
                torch.testing.assert_close(module.weight.index_select(axis, keep), source.index_select(axis, keep), rtol=0, atol=0)
        self.assertFalse(any(isinstance(module, PackedLowBitLinear) for module in self.model.modules()))
        for key in before:
            if '.weight' not in key or not any(name in key for name in ('_proj.',)):
                torch.testing.assert_close(self.model.state_dict()[key], before[key], rtol=0, atol=0)
        restored = Trajectory(original, self.records, lambda **kwargs: None)
        restored.masks = {key: value.clone() for key, value in trajectory.masks.items()}
        restored.apply()
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(original.state_dict()[key], value, rtol=0, atol=0)
        self.assertEqual(trajectory.sparsity(), restored.sparsity())
        with self.assertRaises(ValueError): restored.apply(packed=True)
        old = {key: value.clone() for key, value in trajectory.masks.items()}
        updated_scores = trajectory.scores()
        self.assertTrue(any(not torch.equal(scores[key]['new_1st'], updated_scores[key]['new_1st']) for key in scores))
        trajectory.prune(updated_scores, torch.tensor(.3, device='cuda'))
        self.assertTrue(all(not torch.any(value & ~trajectory.masks[key]) for key, value in old.items()))

    def test_native_qwen3_matches_explicit_pruned_head_gating(self):
        trajectory = Trajectory(self.model, self.records, lambda **kwargs: None)
        trajectory.masks[3, 'self_attn'][1] = True
        trajectory.masks[3, 'mlp'][2:6] = True
        trajectory.apply()
        scores = trajectory.scores()
        with torch.no_grad(): expected = self.model(self.records[0][0].cuda()).logits
        mask = trajectory.masks[3, 'self_attn'].repeat_interleave(trajectory.hd).cuda()
        def zero_heads(module, args):
            value = args[0].clone(); value[..., mask] = 0
            return (value,)
        hook = self.model.model.layers[3].self_attn.o_proj.register_forward_pre_hook(zero_heads)
        try:
            with torch.no_grad(): observed = self.model(self.records[0][0].cuda()).logits
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            gated_scores = trajectory.scores()
            for key in scores:
                torch.testing.assert_close(scores[key]['new_1st'], gated_scores[key]['new_1st'], rtol=0, atol=0)
        finally: hook.remove()


if __name__ == '__main__':
    unittest.main()
