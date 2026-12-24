"""Actual group-64 repacking and joint local perturbations from shared caches."""
import itertools
import time
import torch
from torch.nn import functional as F

from core.lowbit import PackedLowBitLinear
from methods.stripv16.attention import _batch, rope, softmax_direction
from methods.stripv16.lowbit import geometry, query_coordinates
from .allocation import prefix_sizes


def effective(weight, indices, axis):
    result = weight.clone()
    if indices:
        ids = torch.tensor(sorted(indices), device=weight.device, dtype=torch.long)
        low = PackedLowBitLinear(weight.index_select(axis,ids), 1).weight(weight.dtype)
        result.index_copy_(axis, ids, low)
    return result.float()


def rms_direction(raw, delta, gain, epsilon):
    inverse = (raw.square().mean(-1,keepdim=True)+epsilon).rsqrt()
    return gain*(delta*inverse-raw*(raw*delta).mean(-1,keepdim=True)*inverse.pow(3))


def components(delta, gradient, factor, relevance):
    return torch.stack((delta.square().sum(-1).sum(),
        ((delta@factor).square()*relevance).sum(),
        ((delta*gradient).sum(-1).square()/gradient.square().sum(-1).clamp_min(1e-30)).sum()))


def cost_record(total, samples, width):
    base,spectral,direct = (total.double()/samples).cpu().tolist()
    cost = base+width*spectral+direct
    if not torch.isfinite(torch.tensor(cost)) or cost < 0:
        raise ValueError('Nonfinite joint package score')
    return dict(cost=cost, base=base, spectral=spectral, direct=direct)


def sparse_rows(delta):
    ids = delta.ne(0).any(1).nonzero().flatten()
    return ids, delta[ids].contiguous(), delta.shape[0]


def project_rows(x, prepared):
    ids,weight,width = prepared
    result = x.new_zeros((*x.shape[:-1],width))
    if len(ids):
        result.index_copy_(-1,ids,F.linear(x,weight))
    return result


def sparse_columns(delta):
    ids = delta.ne(0).any(0).nonzero().flatten()
    return ids,delta[:,ids].contiguous(),delta.shape[0]


def project_columns(x, prepared):
    ids,weight,width = prepared
    return F.linear(x[...,ids],weight) if len(ids) else x.new_zeros((*x.shape[:-1],width))


class LayerPackages:
    def __init__(self, layer, source, masks, statistics, factors, config):
        self.layer=layer; self.source=source; self.masks=masks; self.statistics=statistics
        self.config=config; self.geo=geometry(config)
        self.device=next(layer.self_attn.q_norm.parameters()).device
        self.factors={name:torch.load(path,weights_only=True)['u'].to(self.device).float() for name,path in factors.items()}
        self.relevance={}
        for name in ('mlp','attn'):
            r=statistics[name]['relevance'].to(self.device).float()
            self.relevance[name]=r/r.sum().clamp_min(1e-30)
        self.weights={name:source['attention'][name].weight.to(self.device) for name in source['attention']}
        self.mlp_weights={name:getattr(source['mlp'],name+'_proj').weight.to(self.device) for name in ('gate','up','down')}
        self.current_down=effective(self.mlp_weights['down'],masks['mlp'],1)
        self.current_attn={name:effective(weight, self.coordinates(name,masks),1 if name=='o_proj' else 0)
                           for name,weight in self.weights.items()}
        # Reuse one layer's detached cache on device across its many options.
        self.records=[{name:value.to(self.device) for name,value in record.items()}
                      for record in statistics['attn']['records']]
        self.mlp_cache={name:torch.cat(statistics['mlp'][key]).to(self.device)
                        for name,key in [('x','inputs'),('z','z'),('a','gate'),('up','up'),('g','gradients')]}

    def coordinates(self,name,masks):
        ids=masks['qk' if name in ('q_proj','k_proj') else 'vo']
        return query_coordinates(ids,self.config) if name in ('q_proj','o_proj') else sorted(ids)

    @torch.no_grad()
    def mlp(self, proposed, batch=64):
        new=sorted(set(proposed)-self.masks['mlp'])
        if not new:
            return dict(cost=0.,base=0.,spectral=0.,direct=0.,regrouped_old_l2=0.)
        row=self.statistics['mlp']; dev=self.device
        ids=torch.tensor(new,device=dev,dtype=torch.long)
        changes={name:(PackedLowBitLinear(w[ids],1).weight(w.dtype).float()-w[ids].float())
                 for name,w in self.mlp_weights.items() if name!='down'}
        next_down=effective(self.mlp_weights['down'],proposed,1)
        difference=next_down-self.current_down
        old=sorted(self.masks['mlp'])
        regrouped=float(difference[:,old].square().sum()) if old else 0.
        prepared=sparse_columns(difference)
        x,z,a,up,g=[self.mlp_cache[key] for key in ('x','z','a','up','g')]
        total=torch.zeros(3,device=dev,dtype=torch.float64)
        for start in range(0,len(x),batch):
            sl=slice(start,start+batch)
            xx=x[sl].to(dev).float(); zz=z[sl].to(dev).float()
            aa=a[sl].to(dev).float()[:,ids]+F.linear(xx,changes['gate'])
            uu=up[sl].to(dev).float()[:,ids]+F.linear(xx,changes['up'])
            dz=F.silu(aa)*uu-zz[:,ids]
            dy=F.linear(dz,next_down[:,ids])+project_columns(zz,prepared)
            total+=components(dy,g[sl].to(dev).float(),self.factors['mlp'],self.relevance['mlp']).double()
        return dict(**cost_record(total,len(x),self.geo['hidden']),regrouped_old_l2=regrouped)

    @torch.no_grad()
    def attention(self,qk,vo,batch=8,token_batch=2048):
        if set(qk)==self.masks['qk'] and set(vo)==self.masks['vo']:
            return dict(cost=0.,base=0.,spectral=0.,direct=0.,regrouped_old_l2=0.)
        masks=dict(qk=set(qk),vo=set(vo)); dev=self.device; geo=self.geo
        changes={}; next_o=None
        for name,weight in self.weights.items():
            proposed=effective(weight,self.coordinates(name,masks),1 if name=='o_proj' else 0)
            changes[name]=proposed-self.current_attn[name]
            if name=='o_proj':next_o=proposed
        prepared={name:sparse_rows(changes[name]) for name in ('q_proj','k_proj','v_proj')}
        delta_o=sparse_columns(changes['o_proj'])
        old=query_coordinates(self.masks['vo'],self.config)
        regrouped=float(changes['o_proj'][:,old].square().sum()) if old else 0.
        total=torch.zeros(3,device=dev,dtype=torch.float64)
        records=sorted(self.records,key=lambda r:len(r['x']))
        heads,groups,dim,repeat=[geo[k] for k in ('heads','kv_heads','head_dim','repeat')]
        attention=self.layer.self_attn
        start=0
        while start<len(records):
            selected=records[start:start+batch]
            while len(selected)>1 and len(selected)*len(selected[-1]['x'])>token_batch:
                selected=selected[:-1]
            values=_batch(selected,dev)
            x=values['x'].float(); b,tokens,_=x.shape
            lengths=values['lengths']; arange=torch.arange(b,device=dev)
            cos,sin=values['cos'],values['sin']
            cq,sq=cos[arange,lengths-1][:,None],sin[arange,lengths-1][:,None]
            q=rope(values['qn'],cq,sq).float()
            k=rope(values['kn'].permute(0,2,1,3),cos[:,None],sin[:,None]).float()
            kh=k.repeat_interleave(repeat,1)
            logits=(q[:,:,None]*kh).sum(-1)*attention.scaling+values['bias'].float()[:,None]
            logits.masked_fill_(torch.arange(tokens,device=dev)[None,None]>=lengths[:,None,None],-torch.inf)
            prob=logits.softmax(-1)
            dq0=project_rows(x[arange,lengths-1],prepared['q_proj']).reshape(b,heads,dim)
            dk0=project_rows(x,prepared['k_proj']).reshape(b,tokens,groups,dim).permute(0,2,1,3)
            dq=rms_direction(values['qr'].float(),dq0,attention.q_norm.weight.float(),attention.q_norm.variance_epsilon)
            dk=rms_direction(values['kr'].permute(0,2,1,3).float(),dk0,attention.k_norm.weight.float(),attention.k_norm.variance_epsilon)
            dq=rope(dq,cq.float(),sq.float())
            dk=rope(dk,cos[:,None].float(),sin[:,None].float()).repeat_interleave(repeat,1)
            dl=((dq[:,:,None]*kh).sum(-1)+(q[:,:,None]*dk).sum(-1))*attention.scaling
            da=softmax_direction(prob,dl)
            v=values['v'].permute(0,2,1,3).float().repeat_interleave(repeat,1)
            dv=project_rows(x,prepared['v_proj']).reshape(b,tokens,groups,dim).permute(0,2,1,3).repeat_interleave(repeat,1)
            dz=(da[...,None]*(v+dv)+prob[...,None]*dv).sum(2).reshape(b,-1)
            dy=F.linear(dz,next_o)+project_columns(values['z'].float(),delta_o)
            total+=components(dy,values['g'].float(),self.factors['attn'],self.relevance['attn']).double()
            start+=len(selected)
        return dict(**cost_record(total,len(records),geo['hidden']),regrouped_old_l2=regrouped)


@torch.no_grad()
def build_options(evaluator, orders, tables, index, step, batch=8, refinement=0, emit=lambda **kw:None):
    old=evaluator.masks; geo=evaluator.geo
    sizes={family:prefix_sizes(geo['mlp'] if family=='mlp' else geo['kvwidth'],len(old[family]),step,refinement)
           for family in ('mlp','qk','vo')}
    def membership(family,k):
        return sorted(old[family]|set(map(int,orders[family][:k])))
    groups=[]
    for module in ('mlp','attn'):
        options=[]
        counts=[(k,) for k in sizes['mlp']] if module=='mlp' else list(itertools.product(sizes['qk'],sizes['vo']))
        for number,ks in enumerate(counts):
            start=time.perf_counter()
            if module=='mlp':
                masks=dict(mlp=membership('mlp',ks[0])); score=evaluator.mlp(masks['mlp'])
                byte=int(tables['mlp'][len(masks['mlp'])])
            else:
                masks=dict(qk=membership('qk',ks[0]),vo=membership('vo',ks[1]))
                score=evaluator.attention(masks['qk'],masks['vo'],batch=batch)
                byte=int(tables['qk'][len(masks['qk'])]+tables['vo'][len(masks['vo'])])
            options.append(dict(layer=index,module=module,masks=masks,bytes=byte,
                                new_counts=list(ks),counts={k:len(v) for k,v in masks.items()},
                                seconds=time.perf_counter()-start,**score))
            emit(event='joint_package_scored',layer=index,module=module,package=number+1,
                 packages_total=len(counts),new_counts=list(ks),bytes=byte,**score)
        groups.append(options)
    return groups
