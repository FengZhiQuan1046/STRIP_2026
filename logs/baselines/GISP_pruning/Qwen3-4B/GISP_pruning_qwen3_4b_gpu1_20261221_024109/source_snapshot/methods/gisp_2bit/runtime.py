"""Qwen3 adapter preserving upstream GISP scores, schedule and skip policy."""
import ast
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from core.lowbit import PackedLowBitLinear

SOURCE=Path('/workspace/P78123011/GISP/external_code/GISP/pruners/grad_sp_global.py')

def upstream_score():
    tree=ast.parse(SOURCE.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='grad_sp_global')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='global_grad_sp')
    fn=next(n for n in method.body if isinstance(n,ast.FunctionDef) and n.name=='obtain_info_iterative')
    env=dict(torch=torch,tqdm=lambda x,**kw:x)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(SOURCE),'exec'),env)
    return env,env['obtain_info_iterative']

def projections(model):
    for i,l in enumerate(model.model.layers):
        for block,names in [('self_attn',('q_proj','k_proj','v_proj','o_proj')),('mlp',('gate_proj','up_proj','down_proj'))]:
            for name in names:yield i,block,name,getattr(getattr(l,block),name)

class MixedLinear(nn.Module):
    """Packed selected rows or columns; all complementary weights remain BF16."""
    def __init__(self,weight,selected,axis,bias=None):
        super().__init__();self.axis=axis
        self.in_features=weight.shape[1];self.out_features=weight.shape[0]
        self.register_buffer('low',selected.nonzero().flatten().to(weight.device))
        self.register_buffer('high',(~selected).nonzero().flatten().to(weight.device))
        self.register_buffer('high_weight',weight.index_select(axis,self.high).clone())
        self.quant=PackedLowBitLinear(weight.index_select(axis,self.low),2) if len(self.low) else None
        self.register_buffer('bias',None if bias is None else bias.detach().clone())
    def forward(self,x):
        if self.axis==1:
            y=F.linear(x.index_select(-1,self.high),self.high_weight)
            if self.quant is not None:y=y+self.quant(x.index_select(-1,self.low))
        else:
            y=x.new_zeros((*x.shape[:-1],self.out_features))
            y.index_copy_(-1,self.high,F.linear(x,self.high_weight))
            if self.quant is not None:y.index_copy_(-1,self.low,self.quant(x))
        return y if self.bias is None else y+self.bias

class Trajectory:
    def __init__(self,model,records,emit):
        self.model=model;self.records=records;self.emit=emit
        self.layers=model.model.layers;self.hd=model.config.head_dim
        self.heads=model.config.num_attention_heads;self.width=model.config.intermediate_size
        self.original={(i,b,n):m.weight.detach().cpu().clone() for i,b,n,m in projections(model)}
        self.masks={(i,b):torch.zeros(self.heads if b=='self_attn' else self.width,dtype=torch.bool)
                    for i in range(len(self.layers)) for b in ('self_attn','mlp')}
        self.buckets={}
        for ids,labels,pos in records:self.buckets.setdefault((bool(pos),ids.shape[1]),[]).append((ids,labels))
        self.env,self.score_fn=upstream_score()
        self.layer_mapping={'attn':{'block':'self_attn',**{k:'self_attn.'+v for k,v in zip(('q','k','v','o'),('q_proj','k_proj','v_proj','o_proj'))}},
                            'mlp':{'block':'mlp','u':'mlp.up_proj','g':'mlp.gate_proj','d':'mlp.down_proj'}}
        self.config=SimpleNamespace(task=SimpleNamespace(prune=SimpleNamespace(prune_modules='all',taylor='param_first',prune_separate=False)))
        self.data_pos={0:torch.empty(sum(bool(r[2]) for r in records),0)}
        self.data_neg={0:torch.empty(sum(not bool(r[2]) for r in records),0)}
    def get_layers(self):return self.layers
    def fill_information(self):
        self.model.requires_grad_(False)
        for _,_,_,m in projections(self.model):m.weight.requires_grad_(True)
        losses=[]
        for positive in (False,True):
            self.model.zero_grad(set_to_none=True);done=0
            for (pos,length),rows in self.buckets.items():
                if pos!=positive:continue
                native_batch=1 if length>512 else 4 if length>256 else 8 if length>128 else 16 if length>64 else 32 if length>=32 else 64
                for start in range(0,len(rows),native_batch):
                    chunk=rows[start:start+native_batch]
                    counts=[int((labels[:,1:]!=-100).sum()) for _,labels in chunk]
                    # Reproduce upstream batch token-mean CE times batch size,
                    # using microbatches with the exact supervised-token weights.
                    for (ids,labels),count in zip(chunk,counts):
                        loss=self.model(input_ids=ids.cuda(),labels=labels.cuda(),use_cache=False).loss
                        loss=loss*(len(chunk)*count/sum(counts))
                        if not torch.isfinite(loss):raise ValueError('Nonfinite calibration loss')
                        loss.backward();losses.append(float(loss.detach()));done+=1
                        if done%64==0:self.emit(event='gradient_progress',positive=positive,options_done=done)
            if not positive:
                for _,_,_,m in projections(self.model):
                    m.weight.grad_neg=m.weight.grad.detach().cpu();m.weight.grad=None
        return sum(losses)/len(losses)
    def scores(self):
        self.env.update(self=self,layers=self.layers,is_gqa=True,head_dim=self.hd,
            intermediate_size=self.width,hidden_dim=self.model.config.hidden_size,
            find_layers=lambda l:{n:m for n,m in l.named_modules() if isinstance(m,nn.Linear)})
        with torch.enable_grad():result=self.score_fn(0)[0]
        for _,_,_,m in projections(self.model):
            m.weight.grad=None
            if hasattr(m.weight,'grad_neg'):del m.weight.grad_neg
        self.model.requires_grad_(False)
        return result
    def select(self,scores,ratio):
        vectors=[];keys=[]
        for block in ('self_attn','mlp'):
            for i in range(len(self.layers)):
                key=(i,block);v=scores[f'{i}.{block}']['new_1st'].float().clone()
                if not torch.isfinite(v).all():raise ValueError('Nonfinite structural score')
                v[self.masks[key]]=0
                if i not in range(int(len(self.layers)*.1),len(self.layers)-1):v.fill_(float('inf'))
                keys.append(key);vectors.append(v)
        allscores=torch.cat(vectors);allscores+=allscores.min().abs()
        rank=len(allscores)-int(len(allscores)*(1-float(ratio)))+1
        threshold=allscores.kthvalue(min(rank,len(allscores))).values
        if not torch.isfinite(threshold):raise ValueError('Schedule exhausted eligible structures')
        offset=0
        for key,v in zip(keys,vectors):
            self.masks[key]|=(allscores[offset:offset+len(v)]<=threshold);offset+=len(v)
    def selected(self,i,b,n):
        ids=self.masks[i,b]
        if b=='self_attn':
            if n in ('k_proj','v_proj'):return None
            return ids.repeat_interleave(self.hd)
        return ids
    @torch.no_grad()
    def apply(self,packed=False):
        for i,b,n,m in list(projections(self.model)):
            mask=self.selected(i,b,n)
            if mask is None or not mask.any():continue
            axis=1 if n in ('down_proj','o_proj') else 0
            w=self.original[i,b,n].to(m.weight.device)
            if packed:
                setattr(getattr(self.layers[i],b),n,MixedLinear(w,mask,axis,m.bias))
            else:
                ids=mask.nonzero().flatten().to(w.device)
                q=PackedLowBitLinear(w.index_select(axis,ids),2)
                w.index_copy_(axis,ids,q.weight(w.dtype));m.weight.copy_(w)
    def selected_fraction(self):
        chosen=0
        for i,b,n,m in projections(self.model):
            mask=self.selected(i,b,n)
            if mask is not None:chosen+=int(mask.sum())*(m.weight.shape[0] if n in ('down_proj','o_proj') else m.weight.shape[1])
        # Match upstream count_params(): decoder parameters, excluding embeddings/head.
        total=sum(p.numel() for l in self.layers for p in l.parameters())
        return chosen/total
