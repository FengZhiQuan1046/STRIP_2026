"""CPU integration check against GISP's own evaluator, using a tiny random LM."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer,GPT2Config,GPT2LMHeadModel
from methods.stripv13.stripv13_eval import Loader, evaluate, CACHE, TASKS
from lm_eval.models.huggingface import HFLM
from lm_eval.evaluator import evaluate as harness_evaluate

torch.set_num_threads(4);torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_embd=16,n_layer=1,n_head=2,n_positions=1024,
    bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)).eval()
results=[]
for name in TASKS:
    loader=Loader(name,tok);loader.dataset=loader.dataset.select(range(2));loader.accel=False
    score,_=evaluate(model,loader,'cpu')
    wrapped=HFLM(pretrained=model,tokenizer=tok,batch_size=1)
    reference=harness_evaluate(wrapped,{TASKS[name]:loader.task},limit=2,bootstrap_iters=0,log_samples=False)['results'][TASKS[name]]
    for key in ('acc','acc_norm'):
        if key in score:
            assert abs(score[key]-reference[key+',none'])<1e-9,(name,key,score,reference)
    results.append(dict(task=name,acc=score['acc'],acc_norm=score.get('acc_norm'),requests_match=True))
print(json.dumps(results,indent=2))
