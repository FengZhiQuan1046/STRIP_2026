import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from methods.stripv12.stripv12_runtime import BITS, MODES, Rows, Projection, allocate, losses, costs, stage_assignment


class TestV12(unittest.TestCase):
    def test_scores(self):
        u = torch.eye(2)
        x = torch.tensor([[1.,0.],[0.,2.]])
        fmt = torch.tensor([True,False])
        def score(mode):
            return losses(mode,u,torch.ones(2),u,x,fmt,1.)
        a = score(MODES[0])
        torch.testing.assert_close(a[:,0],torch.tensor([.5,2.])/16)
        torch.testing.assert_close(score(MODES[1]),a*torch.tensor([[1.],[2.]]))
        s = score(MODES[2])
        for k,b in enumerate(BITS):
            f = Rows(u,b).unpack()
            ref = torch.stack([((x@u[i,None].T@u[i,None] - x@f[i,None].T@f[i,None])
                                .square().sum(1).mean()) for i in range(2)])
            torch.testing.assert_close(s[:,k].float(),ref)

    def test_budget(self):
        items = [([1.,.1,.01,0.],costs(128,64))]*4
        with self.assertRaises(ValueError):
            allocate(items,1)
        self.assertEqual(allocate(items,4*110),([4]*4,440))
        for b in BITS:
            self.assertEqual(Rows(torch.zeros(2,65),b).unpack().abs().max(),0)

    def test_reasoning(self):
        import run_reasoning
        vocab = {'[PAD]':0,'[UNK]':1,'A':2,'B':3,':':4,'the':5,'Answer':6}
        raw = Tokenizer(WordLevel(vocab,unk_token='[UNK]'))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='[PAD]',unk_token='[UNK]')
        config = Qwen3Config(hidden_size=64,intermediate_size=128,num_hidden_layers=1,
                              num_attention_heads=4,num_key_value_heads=2,head_dim=16,vocab_size=7)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = ''.join(json.dumps(dict(prompt='the\nA: X\nB: Y\nAnswer:',response=c))+'\n' for c in 'ABAB')
            for name in ('train','eval'):
                (root/f'{name}.jsonl').write_text(data)
            for mode in MODES:
                torch.manual_seed(1)
                base = Qwen3ForCausalLM(config).bfloat16()
                attention = base.model.layers[0].self_attn.q_proj.weight.clone()
                out = root/mode
                with patch('torch.optim.AdamW',side_effect=AssertionError('No training')), \
                     patch('torch.save',side_effect=AssertionError('No checkpoints')), \
                     patch('methods.stripv6.stripv6_layer_prompt.AutoTokenizer.from_pretrained',return_value=tok), \
                     patch('methods.stripv6.stripv6_layer_prompt.AutoModelForCausalLM.from_pretrained',return_value=base):
                    result = run_reasoning.main(['--mode',mode,'--task_name','arcc',
                        '--model_name_or_path','tiny','--train_file',str(root/'train.jsonl'),
                        '--validation_file',str(root/'eval.jsonl'),'--output_dir',str(out),
                        '--log_dir',str(out/'logs'),'--stripv12_samples','2','--max_length','32'])
                self.assertFalse(result['storage_cap_enabled'])
                self.assertEqual(result['component_counts'][2],0)
                self.assertTrue(all(result['component_counts'][b]==64 for b in (4,8,16)))
                self.assertEqual(sum(result['component_counts'].values()),192)
                self.assertEqual(result['samples'],4)
                self.assertTrue(torch.equal(attention.cpu(),base.model.layers[0].self_attn.q_proj.weight.cpu()))
                self.assertEqual(len((out/'predictions.jsonl').read_text().splitlines()),4)
                self.assertEqual([r['stage_bits'] for r in result['precision_stages'] if r['representation']=='svd'],[16,8,4])
                self.assertEqual(len(result['precision_stages']),4)
                self.assertTrue(all(r['samples']==4 for r in result['precision_stages']))
                self.assertEqual(result['stage_scope'],'complete_model')
                for bits in (16,8,4):
                    self.assertEqual(len((out/f'predictions_stage_{bits}.jsonl').read_text().splitlines()),4)
                for plot in ('precision_stage_scores.png','cumulative_pruning_accuracy.png'):
                    self.assertTrue((out/'logs'/plot).is_file())
                self.assertTrue((out/'stage_scores.csv').is_file())
                self.assertTrue((out/'stage_precision_counts.csv').is_file())


class PrecisionStageTest(unittest.TestCase):
    def test_no_intermediate_downgrade_is_skipped(self):
        final=[16,8,4,2]
        expected=[[16,16,16,16],[16,8,8,8],[16,8,4,4],[16,8,4,2]]
        self.assertEqual([stage_assignment(final,b) for b in (16,8,4,2)],expected)
        with self.assertRaises(ValueError):stage_assignment(final,3)

    def test_projection_bias_preserved(self):
        matrix=torch.eye(2)
        bias=torch.tensor([.5,-.25],dtype=torch.bfloat16)
        model=Projection(matrix,torch.ones(2),matrix,[16,16],bias)
        x=torch.tensor([[1.,2.]],dtype=torch.bfloat16)
        torch.testing.assert_close(model(x),x+bias)


class QuarterTests(unittest.TestCase):
    def test_nested_quarters(self):
        from methods.stripv12.stripv12_runtime import quarter_assignment
        final=quarter_assignment([[i*8.,i*4.,i*2.,0.] for i in range(16)])
        self.assertEqual([final.count(b) for b in BITS],[4,4,4,4])
        for stage,counts in [(16,[0,0,0,16]),(8,[0,0,12,4]),(4,[0,8,4,4]),(2,[4,4,4,4])]:
            assignment=stage_assignment(final,stage)
            self.assertEqual([assignment.count(b) for b in BITS],counts)

    def test_global_quarters_allow_unequal_layer_shares(self):
        from methods.stripv12.stripv12_runtime import quarter_assignment
        scores=[[i*8.,i*4.,i*2.,0.] for i in range(16)]
        final=quarter_assignment(scores)
        self.assertEqual(final[:4],[2]*4)
        self.assertEqual(final[-4:],[16]*4)
        self.assertEqual([final.count(b) for b in BITS],[4]*4)


class ThirdTests(unittest.TestCase):
    def test_global_nested_thirds(self):
        from methods.stripv12.stripv12_runtime import third_assignment
        bits=third_assignment([[i*8.,i*4.,i*2.,0.] for i in range(12)])
        self.assertEqual([bits.count(b) for b in BITS],[0,4,4,4])
        self.assertEqual(bits[:4],[4]*4)
        self.assertEqual(bits[-4:],[16]*4)
        self.assertEqual(stage_assignment(bits,8).count(8),8)
