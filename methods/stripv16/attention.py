"""Cached analytic QK/VO perturbations, with the V15.5 three-term score."""
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from core.lowbit import PackedLowBitLinear
from .lowbit import dense_weight, geometry


def rotate_half(value):
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), -1)


def rope(value, cos, sin):
    return value * cos + rotate_half(value) * sin


def rope_transpose(vector, cos, sin):
    return vector * cos - rotate_half(vector * sin)


def rms_vjp(raw, vector, gain, epsilon):
    """Analytic transpose Jacobian; no autograd or extra normalization forward."""
    inverse = (raw.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    weighted = vector * gain
    return weighted * inverse - raw * (raw * weighted).sum(-1, keepdim=True) * inverse.pow(3) / raw.shape[-1]


def softmax_direction(probabilities, delta):
    return probabilities * (delta - (probabilities * delta).sum(-1, keepdim=True))


def _batch(records, device):
    result = {}
    for name in ('x', 'kr', 'kn', 'v', 'cos', 'sin', 'bias'):
        result[name] = pad_sequence([row[name] for row in records], batch_first=True).to(device)
    for name in ('qr', 'qn', 'z', 'g'):
        result[name] = torch.stack([row[name] for row in records]).to(device)
    result['lengths'] = torch.tensor([len(row['x']) for row in records], device=device)
    return result


def _components(delta, output, factor, relevance, gradient):
    """Reference score components used by derivative tests, not production calls."""
    dy = delta @ output.T
    return dict(base=dy.square().sum(-1),
                spectral=((dy @ factor).square() * relevance).sum(-1),
                direct=(dy * gradient).sum(-1).square() / gradient.square().sum().clamp_min(1e-30))


@torch.no_grad()
def channel_scores(attention, originals, records, factor, relevance, config, emit=lambda **kw: None,
                   batch_size=8, token_batch=2048):
    """Score all GQA coordinates in batches, without candidate module forwards.

    QK effects are contracted through O Gram/projection matrices; VO effects
    use eight-or-fewer O basis columns. Neither materializes a dense Jacobian.
    """
    device = next(attention.q_norm.parameters()).device
    geo = geometry(config)
    hidden, heads, groups, dim, repeat = [geo[key] for key in ('hidden', 'heads', 'kv_heads', 'head_dim', 'repeat')]
    u = factor['u'].to(device).float()
    relevance = relevance.to(device).float()
    relevance = relevance / relevance.sum().clamp_min(1e-30)
    differences = {}
    for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
        original = originals[name].weight.to(device)
        proposed = PackedLowBitLinear(original, 1).weight(original.dtype)
        differences[name] = proposed.float() - original.float()
    output = dense_weight(attention.o_proj).float()
    group_output = output.reshape(hidden, groups, repeat, dim).permute(1, 2, 3, 0).reshape(groups, repeat * dim, hidden).contiguous()
    gram_qk = group_output @ group_output.transpose(-1, -2)
    projected_qk = group_output @ u
    delta_o = differences['o_proj']
    def coordinates(weight):
        return weight.reshape(hidden, groups, repeat, dim).permute(1, 3, 2, 0).contiguous()
    vo_basis = torch.cat((coordinates(output + delta_o), coordinates(delta_o)), 2)
    gram_vo = vo_basis @ vo_basis.transpose(-1, -2)
    projected_vo = vo_basis @ u
    del vo_basis
    totals = {family: {key: torch.zeros(groups, dim, device=device) for key in ('base', 'spectral', 'direct')}
              for family in ('qk', 'vo')}
    gamma_q = attention.q_norm.weight.float()
    gamma_k = attention.k_norm.weight.float()
    ordered = sorted(records, key=lambda row: len(row['x']))
    start = 0
    while start < len(ordered):
        length = len(ordered[start]['x'])
        count = max(1, min(batch_size, token_batch // max(length, 1)))
        selected = ordered[start:start + count]
        # Respect the largest sequence in the chunk, not only its first row.
        while len(selected) > 1 and len(selected) * len(selected[-1]['x']) > token_batch:
            selected = selected[:-1]
        values = _batch(selected, device)
        x = values['x'].float(); bsz, tokens, _ = x.shape
        lengths = values['lengths']; arange = torch.arange(bsz, device=device)
        cos, sin = values['cos'], values['sin']
        cq, sq = cos[arange, lengths - 1][:, None, :], sin[arange, lengths - 1][:, None, :]
        q = rope(values['qn'], cq, sq).float()
        k = rope(values['kn'].permute(0, 2, 1, 3), cos[:, None], sin[:, None]).float()
        k_heads = k.repeat_interleave(repeat, 1)
        v = values['v'].permute(0, 2, 1, 3).float()
        v_heads = v.repeat_interleave(repeat, 1)
        logits = (q[:, :, None, :] * k_heads).sum(-1) * attention.scaling
        logits += values['bias'].float()[:, None, :]
        valid = torch.arange(tokens, device=device)[None, :] < lengths[:, None]
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        probabilities = logits.softmax(-1)
        delta_q = F.linear(x[arange, lengths - 1], differences['q_proj']).reshape(bsz, heads, dim)
        delta_k = F.linear(x, differences['k_proj']).reshape(bsz, tokens, groups, dim).permute(0, 2, 1, 3)
        delta_v = F.linear(x, differences['v_proj']).reshape(bsz, tokens, groups, dim).permute(0, 2, 1, 3)
        q_sensitivity = rms_vjp(values['qr'].float()[:, :, None, :],
                                rope_transpose(k_heads, cq[:, :, None, :].float(), sq[:, :, None, :].float()),
                                gamma_q, attention.q_norm.variance_epsilon)
        raw_k_heads = values['kr'].permute(0, 2, 1, 3).float().repeat_interleave(repeat, 1)
        k_sensitivity = rms_vjp(raw_k_heads,
                                rope_transpose(q[:, :, None, :], cos[:, None].float(), sin[:, None].float()),
                                gamma_k, attention.k_norm.variance_epsilon)
        delta_logits = (q_sensitivity * delta_q[:, :, None, :]
                        + k_sensitivity * delta_k.repeat_interleave(repeat, 1)) * attention.scaling
        delta_logits = delta_logits.permute(0, 1, 3, 2)
        delta_probabilities = softmax_direction(probabilities[:, :, None, :], delta_logits)
        delta_z = torch.matmul(delta_probabilities, v_heads)
        delta_z = delta_z.reshape(bsz, groups, repeat, dim, dim).permute(0, 1, 3, 2, 4).reshape(bsz, groups, dim, repeat * dim)
        gradient = values['g'].float()
        gradient_norm = gradient.square().sum(-1).clamp_min(1e-30)[:, None, None]
        output_gradient = F.linear(gradient, output.T.contiguous()).reshape(bsz, groups, repeat * dim)
        totals['qk']['base'] += (torch.einsum('bgrs,gst->bgrt', delta_z, gram_qk) * delta_z).sum(-1).clamp_min(0).sum(0)
        projected = torch.einsum('bgrs,gsu->bgru', delta_z, projected_qk)
        totals['qk']['spectral'] += (projected.square() * relevance).sum(-1).sum(0)
        totals['qk']['direct'] += ((delta_z * output_gradient[:, :, None, :]).sum(-1).square() / gradient_norm).sum(0)
        # VO: only the matching value coordinate changes in each shared head.
        delta_value_output = torch.matmul(probabilities.reshape(bsz, groups, repeat, tokens),
                                         delta_v.permute(0, 1, 2, 3))
        dz = delta_value_output.permute(0, 1, 3, 2)
        z = values['z'].float().reshape(bsz, groups, repeat, dim).permute(0, 1, 3, 2)
        coefficients = torch.cat((dz, z), -1)
        totals['vo']['base'] += (torch.einsum('bgrc,grcd->bgrd', coefficients, gram_vo) * coefficients).sum(-1).clamp_min(0).sum(0)
        projected = torch.einsum('bgrc,grcu->bgru', coefficients, projected_vo)
        totals['vo']['spectral'] += (projected.square() * relevance).sum(-1).sum(0)
        delta_output_gradient = F.linear(gradient, delta_o.T.contiguous()).reshape(bsz, groups, repeat, dim).permute(0, 1, 3, 2)
        new_output_gradient = output_gradient.reshape(bsz, groups, repeat, dim).permute(0, 1, 3, 2) + delta_output_gradient
        direction = (coefficients * torch.cat((new_output_gradient, delta_output_gradient), -1)).sum(-1)
        totals['vo']['direct'] += (direction.square() / gradient_norm).sum(0)
        start += len(selected)
        if start == len(ordered) or start % 32 < len(selected):
            emit(event='attention_cached_scores', options_done=start, options_total=len(ordered))
    result = {}
    for family, row in totals.items():
        row = {key: (value / len(ordered)).flatten().cpu() for key, value in row.items()}
        row['score'] = row['base'] + hidden * row['spectral'] + row['direct']
        if not torch.isfinite(row['score']).all():
            raise ValueError('Nonfinite Attention importance')
        result[family] = row
    return result
