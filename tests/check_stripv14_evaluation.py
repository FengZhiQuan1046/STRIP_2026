"""Offline real-task integration: balanced roles, corrected choices, compressed model and GISP parity."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from methods.stripv14.data import prepare_balanced as prepare
from methods.stripv14.evaluation import TASKS, CACHE, Loader, evaluate
from methods.stripv14.runtime import compress, CompressionSettings
from lm_eval.models.huggingface import HFLM
from lm_eval.evaluator import evaluate as harness_evaluate

parser=argparse.ArgumentParser();parser.add_argument('--compression',choices=['structural','mixed_w4a16','hybrid_qkvo_w4'],default='structural');args=parser.parse_args()
torch.set_num_threads(4);torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
tok.padding_side='left'
guide,search,verify,manifest=prepare(tok,list(TASKS),guide_size=2,search_size=1,verify_size=1,max_length=64,batch=1)
assert len(guide)==16
for task,record in manifest['tasks'].items():
 a,b,c=map(set,[record['indices'][key] for key in ('guide','search','verify')])
 assert not(a&b or a&c or b&c)
config=Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=128,num_hidden_layers=1,
 num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096,tie_word_embeddings=True)
config._attn_implementation='sdpa'
model=Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
# Large tokenizer makes embeddings dominate this toy model. Use a feasible small
# byte target; the 20/30/40/50% targets are separately tested on balanced toy models.
budget=compress(model,guide,CompressionSettings(savings=.0005,tolerance=.0001,mixed_precision=args.compression=='mixed_w4a16',hybrid_precision=args.compression=='hybrid_qkvo_w4',head_alignment=2,
 min_head_dim=2,min_deu_rank=1,width_alignment=1,max_positions=16,probe_examples=2,refresh_calibration=False))
assert budget['budget_met']
for name in TASKS:
 loader=Loader(name,tok,batch=1);loader.dataset=loader.dataset.select(range(2))
 if name=='siqa':
  doc=loader.dataset[0]
  assert loader.task.doc_to_choice(doc)==[doc[k] for k in ('answerA','answerB','answerC')]
 score,_=evaluate(model,loader,'cpu')
 wrapped=HFLM(pretrained=model,tokenizer=tok,batch_size=1)
 ref=harness_evaluate(wrapped,{TASKS[name]:loader.task},limit=2,bootstrap_iters=0,log_samples=False)['results'][TASKS[name]]
 for metric in ('acc','acc_norm'):
  if metric in score:assert abs(score[metric]-ref[metric+',none'])<1e-9,(name,metric)
 assert score['samples']==2 and score['evaluation_protocol']=='stripv14_gisp_zero_shot_siqa_rendered_v1'
 print('PASS',name,flush=True)
print('Balanced training roles and all-eight-task compressed-model GISP parity PASS')
