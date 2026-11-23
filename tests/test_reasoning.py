import unittest
import torch
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
from transformers import BertTokenizerFast, LlamaConfig, LlamaForSequenceClassification, LlamaForCausalLM
import run_reasoning, run_generation, run_glue

class CopiedRunnerTest(unittest.TestCase):
    @patch.dict('os.environ', {'ACCELERATE_USE_CPU':'true'})
    def test_three_copied_training_loops(self):
        for mode in ("lora", "molora"):
            with self.subTest(mode=mode):
                self.check_runners(mode)

    def check_runners(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            torch.set_num_threads(1)
            base=root/'llama';base.mkdir()
            (base/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\nyes\nno\n')
            t=BertTokenizerFast(vocab_file=str(base/'vocab.txt'),eos_token='[SEP]');t.model_input_names=['input_ids','attention_mask'];t.init_kwargs['model_input_names']=t.model_input_names;t.save_pretrained(base)
            c=LlamaConfig(vocab_size=16,hidden_size=16,intermediate_size=24,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,pad_token_id=0)
            LlamaForSequenceClassification(c).to(torch.bfloat16).save_pretrained(base)
            train=root/'train.jsonl';valid=root/'valid.jsonl'
            rows=[{'question':'hello','passage':'world','answer':bool(i),'sentence':'hello world','label':i} for i in (0,1)]
            for p in (train,valid):p.write_text('\n'.join(json.dumps(row) for row in rows))
            common=['--torch_dtype','bfloat16','--model_name_or_path',str(base),'--train_file',str(train),'--validation_file',str(valid),'--mode',mode,'--max_train_steps','1','--eval_steps','1','--lora_rank','4','--num_experts','2','--skip_plot','--log_dir',str(root/'logs'),'--statistics_dir',str(root/'stats')]
            run_reasoning.main(common+['--task_name','boolq','--output_dir',str(root/'reasoning')])
            run_glue.main(common+['--task_name','sst2','--output_dir',str(root/'glue')])
            for module, task, folder in [(run_reasoning, 'boolq', 'reasoning'), (run_glue, 'sst2', 'glue')]:
                module.main(common+['--task_name',task,'--action','predict','--adapter_path',str(root/folder),
                                    '--output_dir',str(root/(folder+'_predict'))])
                self.assertEqual(len(json.loads((root/(folder+'_predict')/'predictions.json').read_text())),2)
            LlamaForCausalLM(c).to(torch.bfloat16).save_pretrained(base)
            for p in (train,valid):p.write_text('\n'.join(json.dumps({'question':'hello','answer':'world'}) for _ in (0,1)))
            run_generation.main(common+['--dataset_name','gsm8k','--output_dir',str(root/'generation'),'--max_new_tokens','2'])
            
            run_generation.main(common+['--dataset_name','gsm8k','--action','predict',
                '--adapter_path',str(root/'generation'),'--output_dir',str(root/'generation_predict'),'--max_new_tokens','2'])
            self.assertEqual(len(json.loads((root/'generation_predict'/'predictions.json').read_text())),2)
            for name in ('reasoning','glue','generation'):
                self.assertTrue((root/name/'adapter.pt').exists())
                state = torch.load(root/name/'adapter.pt', weights_only=True)
                self.assertTrue(all(t.dtype == torch.bfloat16 for t in state.values() if t.is_floating_point()))
                self.assertEqual(json.loads((root/name/'run_config.json').read_text())['mode'], mode)
