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
from stripv12_runtime import BITS, MODES, Rows, allocate, losses, costs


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
                with patch('stripv6_layer_prompt.AutoTokenizer.from_pretrained',return_value=tok), \
                     patch('stripv6_layer_prompt.AutoModelForCausalLM.from_pretrained',return_value=base):
                    result = run_reasoning.main(['--mode',mode,'--task_name','arcc',
                        '--model_name_or_path','tiny','--train_file',str(root/'train.jsonl'),
                        '--validation_file',str(root/'eval.jsonl'),'--output_dir',str(out),
                        '--log_dir',str(out/'logs'),'--stripv12_samples','2','--max_length','32'])
                self.assertLessEqual(result['mlp_bytes'],result['budget_bytes'])
                self.assertEqual(sum(result['component_counts'].values()),192)
                self.assertEqual(result['samples'],4)
                self.assertTrue(torch.equal(attention,base.model.layers[0].self_attn.q_proj.weight))
                self.assertEqual(len((out/'predictions.jsonl').read_text().splitlines()),4)
