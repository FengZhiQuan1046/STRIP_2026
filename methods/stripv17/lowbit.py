"""Real mixed INT4/INT1 projection storage, preserving native Qwen3 geometry."""
import torch
from torch import nn
from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import PackedW4Linear
from methods.stripv16.lowbit import geometry, query_coordinates, dense_weight, PROJECTIONS, FAMILIES
from methods.stripv15_2.runtime import nonpersistent_buffers
from . import ALGORITHM

FORMAT = 'v17_group64_symmetric_int4_int1_v1'


class PackedINT4(PackedW4Linear):
    """Existing signed-nibble format with the validated dynamic-M packed kernel."""
    def forward(self,x):
        if x.is_cuda:
            from accel.v14_w4a16 import linear
            return linear(x,self.packed,self.scales,self.in_features,self.group_size,4)
        return super().forward(x)


class MixedMLP(nn.Module):
    def __init__(self, source, indices):
        super().__init__()
        self.intermediate_size=source.up_proj.out_features
        self.act_fn=source.act_fn
        self.hidden_size=source.up_proj.in_features
        ids=sorted(map(int,indices)); selected=set(ids)
        if len(ids)!=len(selected) or any(i<0 or i>=self.intermediate_size for i in ids):
            raise ValueError('Invalid V17 MLP membership')
        high=[i for i in range(self.intermediate_size) if i not in selected]
        self.register_buffer('selected_indices',torch.tensor(ids,dtype=torch.int32,device=source.up_proj.weight.device))
        for family,rows,packer in [('int1',ids,lambda w:PackedLowBitLinear(w,1)),('int4',high,PackedINT4)]:
            for name in ('gate','up','down'):
                projection=getattr(source,name+'_proj')
                if projection.bias is not None:raise ValueError('Bias-free MLP required')
                weight=projection.weight[:,rows] if name=='down' else projection.weight[rows]
                setattr(self,family+'_'+name,packer(weight) if rows else None)
        self.requires_grad_(False)

    def forward(self,x):
        result=None
        for family in ('int4','int1'):
            gate=getattr(self,family+'_gate')
            if gate is None:continue
            z=self.act_fn(gate(x))*getattr(self,family+'_up')(x)
            value=getattr(self,family+'_down')(z)
            result=value if result is None else result+value
        return result

    def down_weight(self,dtype=torch.bfloat16):
        selected=self.selected_indices.long()
        high=torch.ones(self.intermediate_size,device=selected.device,dtype=torch.bool);high[selected]=False
        result=torch.empty((self.hidden_size,self.intermediate_size),dtype=dtype,device=selected.device)
        if self.int4_down is not None:result[:,high]=self.int4_down.weight(dtype)
        if self.int1_down is not None:result[:,selected]=self.int1_down.weight(dtype)
        return result


class MixedProjection(nn.Module):
    def __init__(self,source,indices,axis):
        super().__init__()
        if source.bias is not None or axis not in (0,1):raise ValueError('Bias-free row/column projection required')
        self.in_features=source.in_features;self.out_features=source.out_features;self.axis=axis
        ids=sorted(map(int,indices));size=source.weight.shape[axis]
        if not ids or len(set(ids))!=len(ids) or ids[0]<0 or ids[-1]>=size:raise ValueError('Invalid V17 projection membership')
        selected=set(ids);device=source.weight.device
        self.register_buffer('low_indices',torch.tensor(ids,device=device,dtype=torch.int32))
        self.register_buffer('high_indices',torch.tensor([i for i in range(size) if i not in selected],device=device,dtype=torch.int32))
        self.low=PackedLowBitLinear(source.weight.index_select(axis,self.low_indices.long()),1)
        self.high=PackedINT4(source.weight.index_select(axis,self.high_indices.long())) if len(self.high_indices) else None
        self.requires_grad_(False)

    def weight(self,dtype=torch.bfloat16):
        result=self.low.packed.new_empty((self.out_features,self.in_features),dtype=dtype)
        result.index_copy_(self.axis,self.low_indices.long(),self.low.weight(dtype))
        if self.high is not None:result.index_copy_(self.axis,self.high_indices.long(),self.high.weight(dtype))
        return result

    def forward(self,x):
        if self.axis==1:
            result=self.low(x.index_select(-1,self.low_indices.long()))
            if self.high is not None:result=self.high(x.index_select(-1,self.high_indices.long()))+result
            return result
        result=x.new_zeros((*x.shape[:-1],self.out_features))
        if self.high is not None:result.index_copy_(-1,self.high_indices.long(),self.high(x))
        result.index_copy_(-1,self.low_indices.long(),self.low(x))
        return result


def install_attention(attention,originals,qk,vo,config):
    device=next(attention.q_norm.parameters()).device
    for family,names in [('qk',('q_proj','k_proj')),('vo',('v_proj','o_proj'))]:
        ids=sorted(qk if family=='qk' else vo);expanded=query_coordinates(ids,config)
        for name in names:
            source=originals[name].to(device)
            try:
                coordinates=expanded if name in ('q_proj','o_proj') else ids
                projection=MixedProjection(source,coordinates,1 if name=='o_proj' else 0) if ids else PackedINT4(source.weight)
                setattr(attention,name,projection)
            finally:source.cpu()
    for family,ids in [('qk',qk),('vo',vo)]:
        attention.register_buffer('v17_'+family+'_indices',torch.tensor(sorted(ids),device=device,dtype=torch.int32))


def initialize(model,originals):
    device=next(model.parameters()).device
    for layer,source in zip(model.model.layers,originals):
        master=source['mlp'].to(device)
        try:layer.mlp=MixedMLP(master,[])
        finally:master.cpu()
        install_attention(layer.self_attn,source['attention'],set(),set(),model.config)


def protected_digest(model):
    import hashlib
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if '.mlp.' in name or '.v17_' in name or any('.self_attn.'+n+'.' in name for n in PROJECTIONS):continue
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def restore_checkpoint(path,device='cpu'):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('algorithm')!=ALGORITHM or saved.get('quantization_format')!=FORMAT:
        raise ValueError('Not a V17 mixed INT4/INT1 checkpoint')
    config=Qwen3Config.from_dict(saved['model_config']);config._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    model.model.rotary_emb=Qwen3RotaryEmbedding(config)
    state=saved['state_dict']
    for i,layer in enumerate(model.model.layers):
        ids=state[f'model.layers.{i}.mlp.selected_indices'].tolist()
        layer.mlp=MixedMLP(layer.mlp,ids)
        source={name:getattr(layer.self_attn,name) for name in PROJECTIONS}
        qk=state[f'model.layers.{i}.self_attn.v17_qk_indices'].tolist()
        vo=state[f'model.layers.{i}.self_attn.v17_vo_indices'].tolist()
        install_attention(layer.self_attn,source,set(qk),set(vo),config)
    model.load_state_dict(state,strict=True)
    for name,value in saved.get('nonpersistent_buffers',{}).items():
        prefix,_,key=name.rpartition('.');module=model.get_submodule(prefix) if prefix else model
        if key not in module._non_persistent_buffers_set:raise ValueError('Unknown runtime buffer: '+name)
        module._buffers[key]=value
    model.to(device);model.model.rotary_emb.original_inv_freq=model.model.rotary_emb.inv_freq
    return model
