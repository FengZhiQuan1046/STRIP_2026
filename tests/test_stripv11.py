"""Two complete narrow MLPs: all channels retained, one BF16, all three other weights INT4."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM

from methods.stripv11.stripv11_layers import SplitPrecisionMLP, FixedLinear, PackedW4Linear, tensor_bytes


class Gated(nn.Module):
    def __init__(self,bias=False):
        super().__init__()
        self.up_proj=nn.Linear(6,12,bias=bias)
        self.gate_proj=nn.Linear(6,12,bias=bias)
        self.down_proj=nn.Linear(12,6,bias=bias)
        self.act_fn=nn.SiLU()
    def forward(self,x):return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))


class StripV11Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):torch.manual_seed(31)

    def test_unquantized_two_mlps_exact_shape_and_capacity(self):
        for bias in (False,True):
            original=Gated(bias)
            split=SplitPrecisionMLP(original,[7,0,3,10],quantize_format=False)
            x=torch.randn(2,3,6)
            torch.testing.assert_close(split(x),original(x),rtol=1e-5,atol=1e-6)
            self.assertEqual(split.int4_mlp.intermediate_size,4)
            self.assertEqual(split.bf16_mlp.intermediate_size,8)
            self.assertEqual(set(split.int4_indices)|set(split.bf16_indices),set(range(12)))
            self.assertFalse(set(split.int4_indices)&set(split.bf16_indices))
            count=0
            for branch in (split.int4_mlp,split.bf16_mlp):
                count+=sum(getattr(branch,kind+'_proj').values.numel() for kind in ('up','gate','down'))
            self.assertEqual(count,3*6*12)
            self.assertEqual(split.int4_mlp.gate_proj.values.shape,(4,6))
            self.assertEqual(split.bf16_mlp.gate_proj.values.shape,(8,6))

    def test_three_int4_weights_other_branch_bf16(self):
        original=Gated(True).to(torch.bfloat16)
        split=SplitPrecisionMLP(original,[0,1,2,3],group_size=8)
        for kind in ('up','gate','down'):
            low=getattr(split.int4_mlp,kind+'_proj')
            high=getattr(split.bf16_mlp,kind+'_proj')
            self.assertIsInstance(low,PackedW4Linear)
            self.assertEqual(low.packed.dtype,torch.uint8)
            self.assertIsInstance(high,FixedLinear)
            self.assertEqual(high.values.dtype,torch.bfloat16)
        x=torch.randn(7,6,dtype=torch.bfloat16)
        torch.testing.assert_close(split(x),split.int4_mlp(x)+split.bf16_mlp(x)+split.down_bias,rtol=0,atol=0)
        self.assertTrue(torch.isfinite(split(x)).all())
        self.assertFalse(any(p.requires_grad for p in split.parameters()))

    def test_w4_pack_and_real_storage(self):
        w=torch.arange(-7,8).float()[None,:]
        q=PackedW4Linear(w,16)
        torch.testing.assert_close(q.weight(),w)
        original=Gated().to(torch.bfloat16)
        original.up_proj=nn.Linear(64,128,bias=False,dtype=torch.bfloat16)
        original.gate_proj=nn.Linear(64,128,bias=False,dtype=torch.bfloat16)
        original.down_proj=nn.Linear(128,64,bias=False,dtype=torch.bfloat16)
        split=SplitPrecisionMLP(original,list(range(64)),group_size=64)
        self.assertLess(tensor_bytes(split),tensor_bytes(original))
        for ids in ([],list(range(128)),[1,1],[129]):
            with self.assertRaises(ValueError):SplitPrecisionMLP(original,ids)

    def native_case(self,reject=False,final_only=False):
        import run_reasoning
        vocab={'[PAD]':0,'[EOS]':1,'[UNK]':2,'A':3,'B':4,':':5,'the':6,'Answer':7}
        vocab.update({f't{i}':i+8 for i in range(80)})
        t=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));t.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=t,pad_token='[PAD]',eos_token='[EOS]',unk_token='[UNK]')
        config=Qwen3Config(hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,
            num_key_value_heads=1,head_dim=8,vocab_size=len(vocab),pad_token_id=0,eos_token_id=1)
        config._attn_implementation='eager'
        base=Qwen3ForCausalLM(config).to(torch.bfloat16)
        attention={n:(id(p),p.detach().clone()) for n,p in base.named_parameters() if '.self_attn.' in n}
        originals=[layer.mlp for layer in base.model.layers]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,n,offset in [('train',20,0),('eval',6,20)]:
                rows=[dict(prompt=f't{i+offset} the\nA: t1\nB: t2\nAnswer:',response='A' if i%2==0 else 'B') for i in range(n)]
                (root/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            flags=['--mode','stripv11','--task_name','arcc','--model_name_or_path','tiny-qwen3',
                '--train_file',str(root/'train.jsonl'),'--validation_file',str(root/'eval.jsonl'),
                '--output_dir',str(root/'out'),'--log_dir',str(root/'logs'),'--statistics_dir',str(root/'stats'),
                '--stripv11_guide_samples','2','--stripv11_search_samples','2','--stripv11_verify_samples','2',
                '--stripv11_global_int4_fraction','.5','--stripv11_min_int4_channels','4',
                '--stripv11_group_size','8','--stripv11_quant_clips','1.0',
                '--stripv11_format_coverage','.2','--stripv11_min_enrichment','0',
                '--stripv11_max_mlp_error','10000','--stripv11_max_kl','1000','--stripv11_max_accuracy_drop','1',
                '--stripv11_calibration_positions','16','--stripv11_positions_per_example','8',
                '--per_device_eval_batch_size','2','--max_length','32','--torch_dtype','bfloat16']
            if final_only: flags.append('--stripv11_final_eval_only')
            with patch('methods.stripv6.stripv6_layer_prompt.AutoTokenizer.from_pretrained',return_value=tok), \
                 patch('methods.stripv6.stripv6_layer_prompt.AutoModelForCausalLM.from_pretrained',return_value=base), \
                 patch('torch.optim.AdamW',side_effect=AssertionError('No training')), \
                 patch('torch.save',side_effect=AssertionError('No checkpoint')):
                if reject:
                    with patch('methods.stripv11.stripv11_runtime.allowed',return_value=False):
                        result=run_reasoning.main(flags)
                    self.assertEqual(result['best_effort_layers'],[0,1])
                    for r in result['rounds']:
                        self.assertFalse(r['accepted'])
                        self.assertEqual(r['selected']['selection_mode'],'best_effort')
                        def rank(t):
                            return (-t['search']['accuracy'],t['search']['teacher_kl'],t['mlp_relative_squared_error'])
                        self.assertEqual(r['selected'],min(r['trials'],key=rank))
                else:
                    result=run_reasoning.main(flags)
            self.assertEqual(result['optimization_steps'],0)
            self.assertEqual(result['architecture'],'two_complete_mlps')
            self.assertEqual(result['global_int4_allocation']['assigned_int4_channels'],24)
            self.assertEqual(result['global_int4_allocation']['actual_fraction'],.5)
            self.assertEqual(sum(layer.mlp.int4_mlp.intermediate_size for layer in base.model.layers),24)
            self.assertEqual(len(result['cumulative_pruning']),3)
            self.assertEqual(sum(p.get('samples')==6 for p in result['cumulative_pruning']),1 if final_only else 3)
            for layer in base.model.layers:
                self.assertIsInstance(layer.mlp,SplitPrecisionMLP)
                self.assertEqual(layer.mlp.int4_mlp.intermediate_size+layer.mlp.bf16_mlp.intermediate_size,24)
                for kind in ('gate','up','down'):
                    self.assertIsInstance(getattr(layer.mlp.int4_mlp,kind+'_proj'),PackedW4Linear)
            for file in (root/'out').glob('layer_*/partition.json'):
                data=json.loads(file.read_text())
                self.assertEqual(data['int4_width']+data['bf16_width'],data['original_width'])
                self.assertEqual(data['logical_projection_weight_values'],data['original_projection_weight_values'])
            for n,p in base.named_parameters():
                if n in attention:
                    self.assertEqual(id(p),attention[n][0])
                    torch.testing.assert_close(p.detach().cpu(),attention[n][1].cpu(),rtol=0,atol=0)
            self.assertFalse(list((root/'out').rglob('*.pt')))
            for figure in ('cumulative_pruning_accuracy.png','pruning_projection_mix.png','int4_allocation_by_layer.png'):
                self.assertEqual((root/'logs'/figure).exists(),not final_only)

            return result

    def test_rejected_width_transfers_to_next_layer(self):
        from methods.stripv11.stripv11_budget import allocate
        initial=allocate([24,24],[2,1],.5,4,8)
        self.assertEqual(initial[0],[16,8])
        with patch('methods.stripv11.stripv11_runtime.allocate',return_value=initial), \
             patch('methods.stripv11.stripv11_runtime.allowed',side_effect=[True,False,True,True,True,True]) as check:
            result=self.native_case()
        self.assertEqual(check.call_count,6)
        self.assertEqual([r['selected']['int4_width'] for r in result['rounds']],[8,16])
        self.assertEqual(result['rounds'][0]['trials'][0]['rejected'],'cumulative_verification_tolerance')

    def test_only_final_full_evaluation(self):self.native_case(final_only=True)

    def test_native_two_complete_mlps(self):self.native_case()
    def test_best_effort_preserves_architecture_and_budget(self):self.native_case(reject=True)

if __name__=='__main__':unittest.main(verbosity=2)
