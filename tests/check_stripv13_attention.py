"""Structural pruning equals zeroed head contributions, including a cached decode step."""
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM,MistralConfig,MistralForCausalLM
from methods.stripv13.stripv13_attention import physical_prune

torch.set_num_threads(4);torch.manual_seed(42)
for name,conf,cls,kv,dim in [('qwen3',Qwen3Config,Qwen3ForCausalLM,2,16),
        ('llama_gqa',LlamaConfig,LlamaForCausalLM,2,8),('llama_mha',LlamaConfig,LlamaForCausalLM,8,8),
        ('mistral',MistralConfig,MistralForCausalLM,2,8)]:
    config=conf(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=1,
        num_attention_heads=8,num_key_value_heads=kv,head_dim=dim,max_position_embeddings=128)
    config._attn_implementation='sdpa'
    ref=cls(config).eval();pruned=copy.deepcopy(ref)
    remove=[0] if kv==2 else [0,3]
    mask=torch.ones(8*dim)
    for g in remove:mask[g*(8//kv)*dim:(g+1)*(8//kv)*dim]=0
    handle=ref.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda module,args:(args[0]*mask,))
    info=physical_prune(pruned.model.layers[0].self_attn,remove)
    ids=torch.randint(0,128,(2,12))
    with torch.no_grad():
        a=ref(ids,use_cache=True);b=pruned(ids,use_cache=True)
        torch.testing.assert_close(a.logits,b.logits,atol=2e-5,rtol=2e-4)
        token=torch.randint(0,128,(2,1))
        a2=ref(token,past_key_values=a.past_key_values,use_cache=True)
        b2=pruned(token,past_key_values=b.past_key_values,use_cache=True)
        torch.testing.assert_close(a2.logits,b2.logits,atol=2e-5,rtol=2e-4)
    handle.remove()
    assert sum(p.numel() for p in pruned.parameters())<sum(p.numel() for p in ref.parameters())
    print(name,info,'PASS')
# Exercise global, layer-adaptive calibration/scoring on the compressed MLP.
from methods.stripv13.stripv13_attention import prune
from methods.stripv11.stripv11_layers import SplitPrecisionMLP
from torch.utils.data import DataLoader
config=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=128,num_hidden_layers=2,
    num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64)
config._attn_implementation='sdpa'
model=LlamaForCausalLM(config).bfloat16().eval().requires_grad_(False)
for layer in model.model.layers:layer.mlp=SplitPrecisionMLP(layer.mlp,list(range(64)))
class Tokenizer:
 all_special_ids=[]
 def __len__(self):return 128
 def batch_decode(self,ids,**kwargs):return [':' if x[0]==1 else 'token'+str(x[0]) for x in ids]
guide=[dict(input_ids=torch.tensor([[1,5,7,1,8,9,4,3]]),attention_mask=torch.ones((1,8),dtype=torch.long))]
report=prune(model,guide,Tokenizer(),fraction=.25,max_positions=8)
assert report['removed_kv_groups']==1
assert sum(r['original_kv_heads']-r['remaining_kv_heads'] for r in report['layers'])==1
assert torch.isfinite(model(guide[0]['input_ids']).logits).all()
print('Global adaptive allocation through compressed MLP PASS')
