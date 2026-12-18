"""Prediction-only runs must never write model/trajectory checkpoints."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import BertTokenizerFast, LlamaConfig, LlamaForCausalLM
import run_reasoning
from methods.stripv3.stripv3_runtime import BestPredictions


class PredictionOnlyTest(unittest.TestCase):
    def test_no_checkpoint_and_clean_logs(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root/'base'
            base.mkdir()
            (base/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquestion\nyes\nno\n')
            tok = BertTokenizerFast(vocab_file=str(base/'vocab.txt'), eos_token='[SEP]', bos_token='[CLS]')
            tok.save_pretrained(base)
            cfg = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
            LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(base)
            (root/'train.jsonl').write_text('\n'.join(json.dumps(dict(prompt=f'question {i}',response='yes')) for i in range(34)))
            (root/'eval.jsonl').write_text(json.dumps(dict(prompt='new question',response='no')))
            args = ['--mode','stripv3','--stripv3_predictions_only','--model_name_or_path',str(base),
                '--task_name','boolq','--train_file',str(root/'train.jsonl'),'--validation_file',str(root/'eval.jsonl'),
                '--output_dir',str(root/'out'),'--log_dir',str(root/'logs'),'--statistics_dir',str(root/'stats'),
                '--max_source_length','12','--max_target_length','4','--max_new_tokens','2',
                '--max_train_steps','2','--eval_steps','1','--stripv3_scale_rank','2',
                '--stripv3_rank_multiple','2','--stripv3_kv_rank_multiple','2','--stripv3_rounds','1',
                '--stripv3_recovery_steps','1','--stripv3_candidates','1',
                '--stripv3_benchmark_repeats','1','--stripv3_benchmark_decode_tokens','1']
            with patch('torch.save', side_effect=AssertionError('checkpoint write')), \
                 patch('methods.stripv3.stripv3_runtime.save_export', side_effect=AssertionError('export write')):
                run_reasoning.main(args)
            self.assertEqual([p.name for p in (root/'out').iterdir()], ['predictions.json'])
            result = json.loads((root/'out'/'predictions.json').read_text())
            records = [json.loads(line[line.index('{'):]) for line in (root/'logs'/'logging_stripv3.log').read_text().splitlines()]
            self.assertTrue(all(r['type'] in ('hyperparameters','evaluation') for r in records))
            scores = [r['accuracy'] for r in records if 'accuracy' in r]
            self.assertGreaterEqual(len(scores),3)
            self.assertEqual(result['accuracy'],max(scores))
            # Equal/lower scores must preserve the earlier best output.
            self.assertEqual(result['step'],1)

if __name__ == '__main__':
    unittest.main()
