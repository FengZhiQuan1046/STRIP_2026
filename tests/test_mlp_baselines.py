import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from mlp_baselines import convert, PackedLowBitLinear, PackedW4Linear, W8Linear


class BaselineTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_lowbit_fused_matches_reference(self):
        weight = torch.randn(9, 70, device='cuda', dtype=torch.bfloat16)
        x = torch.randn(3, 70, device='cuda', dtype=torch.bfloat16)
        for bits in (1, 2):
            layer = PackedLowBitLinear(weight, bits)
            expected = torch.nn.functional.linear(x, layer.weight(x.dtype))
            torch.testing.assert_close(layer(x), expected, rtol=0.02, atol=0.05)

    def test_modes(self):
        for mode, cls in [('baseline1bit', PackedLowBitLinear), ('baseline2bit', PackedLowBitLinear),
                          ('baseline4bit', PackedW4Linear), ('baseline8bit', W8Linear),
                          ('baselinebf16', torch.nn.Linear)]:
            config = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128,
                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
            base = Qwen3ForCausalLM(config).bfloat16().requires_grad_(False).eval()
            before = {n: t.clone() for n,t in base.state_dict().items()}
            convert(base,mode)
            for n,t in before.items():
                if '.mlp.' not in n or mode=='baselinebf16':
                    self.assertTrue(torch.equal(t,base.state_dict()[n]))
            for layer in base.model.layers:
                for key in ('up_proj','gate_proj','down_proj'):
                    self.assertIsInstance(getattr(layer.mlp,key), cls)
                    if mode in ('baseline1bit','baseline2bit'):
                        projection = getattr(layer.mlp,key)
                        self.assertEqual(projection.packed.numel() * 8 // projection.bits,
                                         projection.out_features * projection.group_size
                                         * ((projection.in_features + projection.group_size - 1)
                                            // projection.group_size))
            self.assertTrue(torch.isfinite(base(torch.tensor([[1,2]])).logits).all())
