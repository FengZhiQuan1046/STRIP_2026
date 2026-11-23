import unittest
import torch
from torch import nn
from models.lora_moe_layer import LoRAMoELinear
from models.mapping import PEFT_TYPE_TO_TUNER_MAPPING

class StructureTest(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(set(PEFT_TYPE_TO_TUNER_MAPPING), {'LORA','MOLORA','STRIPV3'})
    def test_moe_gradient_and_disable(self):
        layer=LoRAMoELinear(nn.Linear(5,4),rank=2,num_experts=3,top_k=2).to(torch.bfloat16)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in layer.parameters()))
        x=torch.randn(2,3,5,dtype=torch.bfloat16)
        torch.testing.assert_close(layer(x),layer.base_layer(x))
        layer(x).square().mean().backward()
        self.assertIsNone(layer.base_layer.weight.grad)
        self.assertGreater(sum(p.weight.grad.abs().sum().item() for p in layer.lora_B['default']),0)
        layer.enable_adapters(False)
        torch.testing.assert_close(layer(x),layer.base_layer(x))
