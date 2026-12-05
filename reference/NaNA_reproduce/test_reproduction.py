"""Regression checks for the Qwen3 gated MLP, untied head and interventions."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

from nana_qwen import capture_inputs, contributions, decompose, intervene, positive_indices, projected_output
from reproduce import aggregate, datasets, evaluate_case, plots, prediction, save_json


class TinyTokenizer:
    def __call__(self, text, **kwargs):
        return BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})

    def encode(self, text, **kwargs):
        return [4, 5]

    def decode(self, ids):
        return "".join(f"tok{i}" for i in ids)


class NaNATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        config = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=3,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
            tie_word_embeddings=False)
        cls.model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
        cls.factors = {i: decompose(layer.mlp.down_proj.weight) for i, layer in enumerate(cls.model.model.layers)}
        cls.inputs = TinyTokenizer()("")

    @torch.inference_mode()
    def test_svd_and_contributions(self):
        layer = self.model.model.layers[0]
        z = torch.randn(24)
        # The output embedding is deliberately untied from the input embedding.
        target = self.model.lm_head.weight[4]
        self.assertFalse(torch.equal(target, self.model.model.embed_tokens.weight[4]))
        scores, _, _ = contributions(self.factors[0], z, target)
        expected = target @ (layer.mlp.down_proj.weight @ z)
        torch.testing.assert_close(scores.sum(), expected, atol=2e-7, rtol=1e-5)
        all_ids = torch.arange(16)
        torch.testing.assert_close(projected_output(self.factors[0], z, all_ids), layer.mlp.down_proj(z), atol=2e-7, rtol=1e-5)
        # SVD sign ambiguity must not change the contribution.
        u, s, vh = self.factors[0]
        flipped = contributions((-u, s, -vh), z, target)[0]
        torch.testing.assert_close(flipped, scores)

    @torch.inference_mode()
    def test_swiglu_capture_and_full_rank_intervention(self):
        expected = {}
        def hook(module, inputs):
            x = inputs[0]
            expected[0] = (module.act_fn(module.gate_proj(x)) * module.up_proj(x))[0, -1]
        handle = self.model.model.layers[0].mlp.register_forward_pre_hook(hook)
        try:
            with capture_inputs(self.model) as activations:
                original = prediction(self.model, self.inputs)
        finally:
            handle.remove()
        torch.testing.assert_close(activations[0], expected[0])
        selected = {i: torch.arange(16) for i in self.factors}
        with intervene(self.model, self.factors, selected, "reconstruct"):
            rebuilt = prediction(self.model, self.inputs)
        torch.testing.assert_close(rebuilt, original, atol=2e-6, rtol=2e-5)
        with intervene(self.model, self.factors, selected, "scale", alpha=0):
            unchanged = prediction(self.model, self.inputs)
        torch.testing.assert_close(unchanged, original, atol=0, rtol=0)

    @torch.inference_mode()
    def test_hook_position_and_cleanup(self):
        module = self.model.model.layers[0].mlp.down_proj
        x = torch.randn(1, 3, 24)
        clean = module(x)
        selected = {0: torch.tensor([0, 1])}
        part = projected_output(self.factors[0], x[0, -1], selected[0])
        with intervene(self.model, self.factors, selected, "ablate"):
            changed = module(x)
        torch.testing.assert_close(changed[:, :-1], clean[:, :-1], atol=0, rtol=0)
        torch.testing.assert_close(changed[0, -1], clean[0, -1] - part)
        self.assertFalse(module._forward_hooks)
        try:
            with intervene(self.model, self.factors, selected, "scale"):
                raise RuntimeError("test cleanup")
        except RuntimeError:
            pass
        self.assertFalse(module._forward_hooks)

    def test_positive_only(self):
        ids = positive_indices(torch.tensor([-3., 0., 1., 2.]), 10)
        self.assertEqual(ids.tolist(), [3, 2])
        self.assertEqual(positive_indices(torch.tensor([-1., 0.]), 5).numel(), 0)

    @torch.inference_mode()
    def test_case_outputs_and_plots(self):
        args = SimpleNamespace(ks=[1, 2], seed=42, methods=["sca", "detector", "random", "neuron"], alphas=[-1., 0., 1.])
        case = {"dataset": "anchors", "case_id": "1", "prompt": "example", "target_text": " test"}
        tokenizer = TinyTokenizer()
        result = evaluate_case(self.model, tokenizer, self.factors, case, args, [1, 2])
        self.assertEqual(len(result["records"]), 20)
        self.assertTrue(result["target_is_multitoken"])
        generalization = evaluate_case(self.model, tokenizer, self.factors,
            {**case, "dataset": "generalization"}, args, [1, 2])
        self.assertEqual(generalization["records"][0]["rank"], 1)
        self.assertEqual(generalization["records"][0]["top1"], 1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            save_json(output / "cases/anchors_001.json", result)
            cases, summary = aggregate(output)
            plots(output, self.factors, cases, summary)
            self.assertTrue((output / "summary.csv").exists())
            self.assertTrue((output / "figures/anchors_pathways.png").exists())
            self.assertEqual(len(cases), 1)

    def test_official_datasets(self):
        data = datasets(100)
        self.assertEqual(len(data), 320)
        self.assertEqual(sum(x["dataset"] == "generalization" for x in data), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
