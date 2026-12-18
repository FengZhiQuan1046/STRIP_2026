import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig,LlamaForCausalLM
from methods.stripv6.stripv6_layer_prompt import FrozenAnswerModel

class PurePromptTest(unittest.TestCase):
    def test_frozen_lm_head_scoring_padding_and_masks(self):
        torch.set_num_threads(1)
        torch.manual_seed(15)
        c=LlamaConfig(hidden_size=8,intermediate_size=12,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,vocab_size=40,pad_token_id=0)
        c._attn_implementation='eager'
        base=LlamaForCausalLM(c).eval()
        ids=torch.tensor([[0,2,3],[2,3,4]])
        mask=(ids!=0).long()
        reference=base(input_ids=ids,attention_mask=mask,use_cache=False).logits[:,-1].float()
        model=FrozenAnswerModel(base,[[10,11],[12,13]]).eval()
        actual=model(ids,mask,choice_mask=torch.tensor([[1,1],[1,0]])).logits
        torch.testing.assert_close(actual[0],torch.stack([reference[0,10:12].logsumexp(0),reference[0,12:14].logsumexp(0)]))
        self.assertLess(actual[1,1],-1e20)
        single=model(ids[:1,1:],mask[:1,1:]).logits[0]
        torch.testing.assert_close(actual[0],single,rtol=1e-5,atol=1e-6)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertFalse(any('lora' in n or 'soft_prompt' in n for n,_ in model.named_parameters()))

    def test_native_prompt_only_entry_no_optimizer_no_checkpoint(self):
        import run_reasoning
        root=Path(__file__).resolve().parents[1]
        base=root/'cache/stripv6_prompt_smoke'
        if not (base/'config.json').exists():self.skipTest('Existing tiny local fixture unavailable')
        with tempfile.TemporaryDirectory() as folder:
            flags=['--mode','stripv6_layer','--stripv6_layer_prompt_only','--reasoning_input_format','prompt_response',
                '--model_name_or_path',str(base),'--task_name','arcc',
                '--train_file',str(base/'reasoning-train.jsonl'),'--validation_file',str(base/'reasoning-eval.jsonl'),
                '--stripv6_guide_samples','2','--stripv6_search_samples','2','--stripv6_verify_samples','2',
                '--per_device_eval_batch_size','2','--max_length','32','--torch_dtype','float32',
                '--log_dir',folder,'--output_dir',folder,'--statistics_dir',folder]
            # The fixture contains three layers. All 18 single-matrix rounds must run without fitting.
            with patch('torch.optim.AdamW',side_effect=AssertionError('Training forbidden')), \
                 patch('torch.save',side_effect=AssertionError('Checkpoint saving forbidden')):
                run_reasoning.main(flags)
            points=json.loads((Path(folder)/'curve_points.json').read_text())
            self.assertEqual(len(points),19)
            self.assertTrue(all(p['samples']==4 and p['adaptation']=='pure_prompt' for p in points))
            cfg=json.loads((Path(folder)/'run_config.json').read_text())
            self.assertEqual(cfg['max_train_steps'],0)
            self.assertFalse(list(Path(folder).glob('*.pt')))
            self.assertTrue((Path(folder)/'cumulative_pruning_accuracy.png').exists())
            self.assertTrue((Path(folder)/'pruning_projection_mix.png').exists())

if __name__=='__main__':unittest.main(verbosity=2)
