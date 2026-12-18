"""Task-gain guidance, FP32 masters, private logs, and bounded screening."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from transformers import LlamaConfig,LlamaForCausalLM
from models.stripv3_model import build_model
from models.stripv3_layer import SpectralLinear,LatentAttention,FactorizedLinear
from methods.stripv3.stripv3_runtime import Compression, deployed, collect
import test_stripv3_predictions as prediction_tests
import run_reasoning


def tiny():
    cfg=LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,
        pad_token_id=0,bos_token_id=1,eos_token_id=2)
    cfg._attn_implementation='eager'
    return LlamaForCausalLM(cfg).to(torch.bfloat16).eval()


def guide():
    return [dict(id=str(i),input_ids=torch.tensor([1,3+i,7,8,9,2]),
        labels=torch.tensor([-100,-100,-100,8,9,2]),prompt_length=3) for i in range(4)]


def args(stage='backbone'):
    return SimpleNamespace(stripv3_stage=stage,stripv3_predictions_only=True,stripv3_max_positions=3,
        stripv3_selector='trajectory',stripv3_gain_selection='task_gradient',stripv3_screening='proxy',
        stripv3_rank_multiple=2,stripv3_kv_rank_multiple=2,stripv3_cache_length=32,stripv3_candidates=2,seed=42)


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(52)

    def test_master_survives_model_cast_and_backprop(self):
        layer=SpectralLinear(torch.nn.Linear(16,12,bias=False).to(torch.bfloat16),2)
        with torch.no_grad():
            layer.lora_scaling.fill_(.000123456)
        old=layer.lora_scaling.detach().clone()
        parameter=layer.lora_scaling
        layer.to(dtype=torch.bfloat16)
        self.assertIs(parameter,layer.lora_scaling)
        self.assertEqual(layer.lora_scaling.dtype,torch.float32)
        self.assertEqual(layer.sigma.dtype,torch.float32)
        torch.testing.assert_close(layer.lora_scaling,old,rtol=0,atol=0)
        self.assertTrue((layer.gains()[layer.scale_indices]>1).all())
        layer(torch.randn(2,3,16,dtype=torch.bfloat16)).float().square().mean().backward()
        self.assertEqual(layer.lora_scaling.grad.dtype,torch.float32)
        self.assertGreater(float(layer.lora_scaling.grad.abs().sum()),0)

    def test_task_gradient_matches_full_native_gain_oracle(self):
        model=build_model(tiny(),['model.layers.0.mlp.down_proj'],r=2).float()
        with tempfile.TemporaryDirectory() as tmp:
            controller=Compression(model,args(),tmp)
            name,layer=next(iter(controller.modules.items()))
            saved_parameter=layer.lora_scaling
            saved_indices=layer.scale_indices.clone()
            layer.scale_indices=torch.arange(len(layer.sigma))
            layer.lora_scaling=torch.nn.Parameter(torch.zeros(len(layer.sigma)))
            expected=[]
            for ex in guide():
                logits=model(input_ids=ex['input_ids'][None],use_cache=False).logits[0,:-1]
                loss=F.cross_entropy(logits,ex['labels'][1:],ignore_index=-100)
                expected.append(torch.autograd.grad(loss,layer.lora_scaling)[0])
            layer.lora_scaling=saved_parameter
            layer.scale_indices=saved_indices
            controller.history[name]={}
            controller.refresh_task_gradients(guide())
            expected=torch.stack(expected)
            a,b=expected[::2].mean(0),expected[1::2].mean(0)
            torch.testing.assert_close(controller.history[name]['gradient_mean'],(a+b)/2,atol=2e-7,rtol=2e-4)
            torch.testing.assert_close(controller.history[name]['gradient_square'],expected.square().mean(0),atol=2e-9,rtol=2e-4)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertIs(layer.lora_scaling,saved_parameter)

    def test_logs_omit_layers_and_deu_indices(self):
        model=build_model(tiny(),['down_proj'],r=2)
        with tempfile.TemporaryDirectory() as tmp:
            controller=Compression(model,args(),tmp)
            with self.assertLogs('stripv3.evaluation',level='INFO') as captured:
                controller.event('search.jsonl',dict(phase='screen',module='private_layer',indices={'deu':[1,2]},guide_damage=.1))
                controller.event('search.jsonl',dict(phase='accept',module='private_layer',indices={'deu':[1,2]},search_nll=.2))
            self.assertEqual(len(captured.output),1)
            text=captured.output[0]
            self.assertNotIn('private_layer',text)
            self.assertNotIn('indices',text)
            self.assertNotIn('deu',text)
            self.assertIn('search_nll',text)

    def test_analytic_bytes_and_proxy_budget_with_native_v(self):
        model=build_model(tiny(),r=2)
        with tempfile.TemporaryDirectory() as tmp:
            controller=Compression(model,args('kv_cache'),tmp)
            controller.select_scaling_directions(guide())
            controller.initialize_kv(guide())
            for name,m in controller.modules.items():
                if name.endswith('v_proj'):
                    m.active=torch.arange(3)
                    m.compressed=True
            # Collect still works after V uses its shared latent fast path.
            samples=collect(model,guide(),controller.modules,'backbone',3)
            self.assertTrue(all(len(value)>0 for value in samples.values()))
            controller.refresh(guide())
            controller.refresh_task_gradients(guide())
            self.assertTrue(all(not getattr(m,'full_value_probe',False) for m in controller.key_modules.values()))
            with patch('methods.stripv3.stripv3_runtime.deployed',side_effect=AssertionError('byte count performed export')):
                actual=controller.cost()
            with deployed(model):
                expected=sum(t.numel()*t.element_size() for t in model.state_dict().values())
                for block in model.model.model.layers:
                    m=block.self_attn
                    k=m.head_dim if m.key_basis is None else m.key_basis.shape[-1]
                    v=m.v_proj.right.shape[0] if isinstance(m.v_proj,FactorizedLinear) else m.config.num_key_value_heads*m.head_dim
                    expected+=2*(m.config.num_key_value_heads*k+v)*32
            self.assertEqual(actual,expected)
            proposals=controller.proxy_proposals(0)
            self.assertGreater(len(proposals),0)
            self.assertLessEqual(len(proposals),2*controller.args.stripv3_candidates)
            families={name.rsplit('::',1)[-1] for name,_ in proposals}
            self.assertGreater(len(families),1)


class OptimizedPredictionOnlyTest(prediction_tests.PredictionOnlyTest):
    def test_no_checkpoint_and_clean_logs(self):
        original=run_reasoning.main
        def optimized(argv):
            return original(argv+['--stripv3_gain_selection','task_gradient','--stripv3_screening','proxy'])
        with patch('run_reasoning.main',side_effect=optimized):
            super().test_no_checkpoint_and_clean_logs()


if __name__=='__main__':
    unittest.main()
