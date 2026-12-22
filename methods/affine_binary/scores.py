"""V15.1 score formula evaluated with Affine binary prototype affine-binary perturbations."""
import torch
from torch.nn import functional as F
from core.lowbit_affine import PackedAffineBinaryLinear

@torch.no_grad()
def channel_scores(mlp,record,factor,statistics,lam=1.,mu=1.,bits=1):
    if bits != 1:raise ValueError("Affine binary prototype requires one sign bit")
    device=mlp.down_proj.weight.device;dtype=mlp.down_proj.weight.dtype
    x=record['mlp_x'].to(device);g=statistics['gradients'].to(device).float()
    if len(x)!=len(g):raise ValueError('Teacher gradient / progressive fit input mismatch')
    z=(mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x)).float()
    qg=PackedAffineBinaryLinear(mlp.gate_proj.weight).weight(dtype)
    qu=PackedAffineBinaryLinear(mlp.up_proj.weight).weight(dtype)
    zq=(mlp.act_fn(F.linear(x,qg))*F.linear(x,qu)).float()
    d=mlp.down_proj.weight.float();dq=PackedAffineBinaryLinear(mlp.down_proj.weight).weight(dtype).float()
    a=z.square().mean(0);b=zq.square().mean(0);c=(z*zq).mean(0)
    base=(a*d.square().sum(0)+b*dq.square().sum(0)-2*c*(d*dq).sum(0)).clamp_min(0)
    u=factor['u'].to(device);r=statistics['relevance'].to(device)
    r=r/r.sum().clamp_min(1e-30)
    p=u.T@d;pq=u.T@dq
    spectral=(a*(r[:,None]*p.square()).sum(0)+b*(r[:,None]*pq.square()).sum(0)-2*c*(r[:,None]*p*pq).sum(0)).clamp_min(0)
    direct=torch.zeros_like(base)
    for start in range(0,len(x),64):
        sl=slice(start,start+64);gg=g[sl]
        delta=z[sl]*(gg@d)-zq[sl]*(gg@dq)
        direct+=(delta.square()/gg.square().sum(-1,keepdim=True).clamp_min(1e-30)).sum(0)/len(x)
    score=base+lam*d.shape[0]*spectral+mu*direct
    if not torch.isfinite(score).all():raise ValueError('Nonfinite DEU channel score')
    return torch.argsort(score,stable=True).cpu(),dict(score=score.cpu(),base=base.cpu(),spectral=spectral.cpu(),direct=direct.cpu())
