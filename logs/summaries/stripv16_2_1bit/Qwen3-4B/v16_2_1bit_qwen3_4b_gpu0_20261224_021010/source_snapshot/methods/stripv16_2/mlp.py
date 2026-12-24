"""V16 MLP perturbation proxy with output and DEU-weighted errors only."""
import torch
from torch.nn import functional as F

from core.lowbit import PackedLowBitLinear


@torch.no_grad()
def channel_scores(mlp, record, factor, statistics, bits=1):
    if bits != 1:
        raise ValueError('V16.2 uses symmetric binary weights')
    device = mlp.down_proj.weight.device
    dtype = mlp.down_proj.weight.dtype
    x = record['mlp_x'].to(device)
    z = (mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)).float()
    qg = PackedLowBitLinear(mlp.gate_proj.weight, bits).weight(dtype)
    qu = PackedLowBitLinear(mlp.up_proj.weight, bits).weight(dtype)
    zq = (mlp.act_fn(F.linear(x, qg)) * F.linear(x, qu)).float()
    d = mlp.down_proj.weight.float()
    dq = PackedLowBitLinear(mlp.down_proj.weight, bits).weight(dtype).float()
    a = z.square().mean(0)
    b = zq.square().mean(0)
    c = (z * zq).mean(0)
    base = (a * d.square().sum(0) + b * dq.square().sum(0) - 2 * c * (d * dq).sum(0)).clamp_min(0)
    u = factor['u'].to(device)
    r = statistics['relevance'].to(device)
    r = r / r.sum().clamp_min(1e-30)
    p = u.T @ d
    pq = u.T @ dq
    spectral = (a * (r[:, None] * p.square()).sum(0) + b * (r[:, None] * pq.square()).sum(0) - 2 * c * (r[:, None] * p * pq).sum(0)).clamp_min(0)
    score = base + d.shape[0] * spectral
    if not torch.isfinite(score).all():
        raise ValueError('Nonfinite V16.2 MLP importance')
    return torch.argsort(score, stable=True).cpu(), dict(score=score.cpu(), base=base.cpu(), spectral=spectral.cpu())
