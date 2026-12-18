"""Real eight-task native data through capture, complete probes and compressed-model selection."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from methods.stripv14.data import prepare
from methods.stripv14.evaluation import CACHE, TASKS
from methods.stripv14.calibration import capture, split_probes
from methods.stripv14.runtime import compress, CompressionSettings

torch.set_num_threads(4);torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
artifact=Path('npz_artifacts/stripv14/verification/all_gisp_calibration_4096')
guide,search,verify,manifest=prepare(tok,list(TASKS),max_tokens_per_task=4096,search_size=2,verify_size=2,artifact_dir=artifact)
assert manifest['option_sequences']==len(guide)
for name,m in manifest['tasks'].items():
    with np.load(m['tensor_artifact']) as arrays:selected=set(arrays['source_question_indices'].tolist())
    assert not selected.intersection(m['search_indices']) and not selected.intersection(m['verify_indices'])
    assert not set(m['search_indices']).intersection(m['verify_indices'])
config=Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=128,num_hidden_layers=1,
    num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096,tie_word_embeddings=True)
config._attn_implementation='sdpa';model=Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
record=capture(model,guide,indices=[0],max_positions=1,probes=64)[0]
assert len(record['x'])==len(guide),'An option sequence was silently skipped'
selection,split=split_probes(record)
assert set(split['fit_datasets'])==set(TASKS) and set(split['selection_datasets'])==set(TASKS)
assert not {r['option_group'] for r in record['fit_probes']}.intersection(r['option_group'] for r in selection['probes'])
result=compress(model,guide,CompressionSettings(savings=.0005,tolerance=.0001,hybrid_precision=True,
    head_alignment=2,min_head_dim=2,min_deu_rank=1,max_positions=16,probe_examples=64))
assert result['budget_met'] and result['layers'][0]['semantic_metric']=='suffix multiple-choice posterior KL'
assert guide.cache_layer is None
out=Path('logs/verification/stripv14/gisp_all_datasets');out.mkdir(parents=True,exist_ok=True)
(out/'calibration_integration.json').write_text(json.dumps(dict(passed=True,tasks=list(TASKS),
    option_sequences=len(guide),probe_split=split,actual_savings=result['actual_savings'],
    semantic_metric=result['layers'][0]['semantic_metric'],all_options_consumed=True),indent=2)+'\n')
print('ALL EIGHT TASKS: native preprocessing, disjoint holds, capture, complete probes and hybrid selection PASS')
