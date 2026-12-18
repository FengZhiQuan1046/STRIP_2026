"""Numeric layer scheduling, full evaluations and no checkpoint writes."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForSequenceClassification

import core.fisher_runtime as fisher_runtime
import methods.stripv6.stripv6_layer_runtime as layer


class LayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_numeric_forward_order(self):
        kinds=('q_proj','k_proj','v_proj','o_proj','up_proj','down_proj')
        names=[f'base.model.layers.{i}.{kind}' for i in (10,2,0) for kind in reversed(kinds)]
        expected=[f'base.model.layers.{i}.{kind}' for i in (0,2,10) for kind in kinds]
        self.assertEqual(sorted(names,key=layer.forward_key),expected)
        with self.assertRaises(ValueError):layer.forward_key('model.q_proj')

    def test_native_loop_order_full_eval_and_outputs(self):
        torch.manual_seed(17)
        config=LlamaConfig(hidden_size=8,intermediate_size=12,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,vocab_size=32,pad_token_id=0,num_labels=2)
        config._attn_implementation='eager'
        args=SimpleNamespace(mode='stripv6_layer',action='train',version='test',time=0,
            lora_rank=32,lora_alpha=64,num_experts=8,topk=2,target_modules=None,adapter_path=None,
            stripv6_guide_samples=2,stripv6_search_samples=2,stripv6_verify_samples=2,
            stripv6_block_size=4,stripv6_align_rank=4,stripv6_bases=['native'],max_eval_samples=None,
            model_name_or_path='tiny-test',task_name='arce',seed=17)
        layer.prepare(args)
        model=fisher_runtime.install(LlamaForSequenceClassification(config),args)
        names={name for name,m in model.named_modules() if hasattr(m,'lora_A') and len(m.lora_A)}
        expected=sorted(names,key=layer.forward_key)
        loader=DataLoader([dict(input_ids=torch.tensor([2,3,4]),attention_mask=torch.ones(3,dtype=torch.long),
            labels=torch.tensor(i%2)) for i in range(4)],batch_size=2)
        captures=[]
        from core.strip_common import collect_guide
        def capture(model,modules,*rest):
            captures.append(list(modules))
            return collect_guide(model,modules,*rest)
        with tempfile.TemporaryDirectory() as folder:
            args.output_dir=args.log_dir=folder
            with patch('methods.stripv6.stripv6_runtime.collect_guide',side_effect=capture), \
                 patch('torch.save',side_effect=AssertionError('No checkpoint writes')):
                layer.run(model,loader,loader,args,layer.make_logger(args),search_loader=loader,verify_loader=loader)
            rounds=json.loads((Path(folder)/'round_details.json').read_text())
            points=json.loads((Path(folder)/'curve_points.json').read_text())
            self.assertEqual([r['selected_modules'] for r in rounds],[[n] for n in expected])
            self.assertEqual(captures,[[n] for n in expected])
            self.assertEqual([p['pruned_matrices'] for p in points],list(range(13)))
            self.assertTrue(all(p['samples']==4 and p['cohort_size']==1 for p in points))
            self.assertTrue(all(p['pruning_order']=='layer_forward' for p in points))
            self.assertTrue(all(len(r['trials'])==19 for r in rounds))
            self.assertEqual(len(json.loads((Path(folder)/'predictions.json').read_text())['predictions']),4)
            self.assertTrue((Path(folder)/'cumulative_pruning_accuracy.png').exists())
            self.assertTrue((Path(folder)/'pruning_projection_mix.png').exists())
            self.assertFalse(list(Path(folder).glob('*.pt')))

    def test_both_native_parsers_accept_mode(self):
        import run_reasoning,run_generation
        with tempfile.TemporaryDirectory() as folder:
            common=['--mode','stripv6_layer','--model_name_or_path','tiny',
                    '--output_dir',folder,'--log_dir',folder,'--statistics_dir',folder]
            reasoning=run_reasoning.parse_args(common+['--task_name','arce'])
            generation=run_generation.parse_args(common+['--task_name','gsm8k'])
            self.assertEqual(reasoning.mode,'stripv6_layer')
            self.assertEqual(generation.mode,'stripv6_layer')

if __name__=='__main__':unittest.main(verbosity=2)
