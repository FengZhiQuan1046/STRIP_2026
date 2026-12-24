"""INT4-to-binary output and DEU contribution errors on current inputs."""
import torch
from torch.nn import functional as F
from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import PackedW4Linear


@torch.no_grad()
def channel_scores(current,source,record,factor,statistics):
    device=current.selected_indices.device;dtype=source.down_proj.weight.dtype
    x=record['mlp_x'].to(device)
    values={}
    for bits,packer in [(4,PackedW4Linear),(1,lambda w:PackedLowBitLinear(w,1))]:
        gate=packer(source.gate_proj.weight).weight(dtype)
        up=packer(source.up_proj.weight).weight(dtype)
        values[bits]=(source.act_fn(F.linear(x,gate))*F.linear(x,up)).float()
    z,zq=values[4],values[1]
    d=current.down_weight(dtype).float()
    dq=PackedLowBitLinear(source.down_proj.weight,1).weight(dtype).float()
    a=z.square().mean(0);b=zq.square().mean(0);c=(z*zq).mean(0)
    base=(a*d.square().sum(0)+b*dq.square().sum(0)-2*c*(d*dq).sum(0)).clamp_min(0)
    u=factor['u'].to(device).float();r=statistics['relevance'].to(device).float();r=r/r.sum().clamp_min(1e-30)
    p=u.T@d;pq=u.T@dq
    spectral=(a*(r[:,None]*p.square()).sum(0)+b*(r[:,None]*pq.square()).sum(0)-2*c*(r[:,None]*p*pq).sum(0)).clamp_min(0)
    score=base+d.shape[0]*spectral
    if not torch.isfinite(score).all():raise ValueError('Nonfinite V17 MLP importance')
    return torch.argsort(score,stable=True).cpu(),dict(score=score.cpu(),base=base.cpu(),spectral=spectral.cpu())
