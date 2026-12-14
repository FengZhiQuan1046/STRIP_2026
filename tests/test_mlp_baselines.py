import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from mlp_baselines import convert, PackedW4Linear, W8Linear


class BaselineTest(unittest.TestCase):
    def test_modes(self):
        for mode, cls in [('baseline4bit', PackedW4Linear), ('baseline8bit', W8Linear), ('baselinebf16', torch.nn.Linear)]:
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
            self.assertTrue(torch.isfinite(base(torch.tensor([[1,2]])).logits).all())
