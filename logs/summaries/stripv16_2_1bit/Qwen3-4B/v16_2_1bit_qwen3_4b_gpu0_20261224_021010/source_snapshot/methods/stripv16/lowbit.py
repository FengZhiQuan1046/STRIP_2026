"""Native Qwen3 attention with mixed row/column projections and strict reload."""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import FixedLinear
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_2.runtime import nonpersistent_buffers

FORMAT = 'v16_symmetric_binary_gqa_qkvo_v1'
PROJECTIONS = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
FAMILIES = ('mlp', 'qk', 'vo')


def dense_weight(module, dtype=torch.bfloat16):
    weight = module.weight
    return weight.to(dtype) if torch.is_tensor(weight) else weight(dtype)


class MixedProjection(nn.Module):
    """Keep original projection dimensions/order, quantizing selected rows/cols."""
    def __init__(self, source, indices, axis, group_size=64):
        super().__init__()
        if source.bias is not None or axis not in (0, 1):
            raise ValueError('Bias-free row/column projections required')
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.axis = axis
        self.group_size = group_size
        size = source.weight.shape[axis]
        ids = sorted(map(int, indices))
        if not ids or len(set(ids)) != len(ids) or ids[0] < 0 or ids[-1] >= size:
            raise ValueError('Invalid selected coordinates')
        selected = set(ids)
        device = source.weight.device
        low = torch.tensor(ids, device=device, dtype=torch.int32)
        high = torch.tensor([i for i in range(size) if i not in selected], device=device, dtype=torch.int32)
        self.register_buffer('low_indices', low)
        self.register_buffer('high_indices', high)
        self.low = PackedLowBitLinear(source.weight.index_select(axis, low.long()), 1, group_size)
        self.high = FixedLinear(source.weight.index_select(axis, high.long())) if len(high) else None
        self.requires_grad_(False)

    def weight(self, dtype=None):
        values = self.low.weight(dtype)
        result = values.new_empty((self.out_features, self.in_features))
        result.index_copy_(self.axis, self.low_indices.long(), values)
        if self.high is not None:
            result.index_copy_(self.axis, self.high_indices.long(), self.high.weight(values.dtype))
        return result

    def forward(self, x):
        if self.axis == 1:
            result = self.low(x.index_select(-1, self.low_indices.long()))
            if self.high is not None:
                result = self.high(x.index_select(-1, self.high_indices.long())) + result
            return result
        result = x.new_zeros((*x.shape[:-1], self.out_features))
        if self.high is not None:
            result.index_copy_(-1, self.high_indices.long(), self.high(x))
        result.index_copy_(-1, self.low_indices.long(), self.low(x))
        return result


def geometry(config):
    h = config.hidden_size
    heads, kv = config.num_attention_heads, config.num_key_value_heads
    d = config.head_dim
    if heads % kv or d % 2:
        raise ValueError('GQA sharing and even RoPE head dimension required')
    return dict(hidden=h, heads=heads, kv_heads=kv, head_dim=d, repeat=heads // kv,
                qwidth=heads * d, kvwidth=kv * d, mlp=config.intermediate_size)


def query_coordinates(indices, config):
    g = geometry(config)
    return sorted((i // g['head_dim'] * g['repeat'] + j) * g['head_dim'] + i % g['head_dim']
                  for i in sorted(indices) for j in range(g['repeat']))


def install_attention(attention, originals, qk, vo, config):
    device = next(attention.q_norm.parameters()).device
    for family, names in [('qk', ('q_proj', 'k_proj')), ('vo', ('v_proj', 'o_proj'))]:
        ids = sorted(qk if family == 'qk' else vo)
        if not ids:
            continue
        expanded = query_coordinates(ids, config)
        for name in names:
            source = originals[name].to(device)
            try:
                coordinates = expanded if name in ('q_proj', 'o_proj') else ids
                setattr(attention, name, MixedProjection(source, coordinates, 1 if name == 'o_proj' else 0))
            finally:
                source.cpu()
    for family, ids in [('qk', qk), ('vo', vo)]:
        key = 'v16_' + family + '_indices'
        value = torch.tensor(sorted(ids), device=device, dtype=torch.int32)
        if key in attention._buffers:
            attention._buffers[key] = value
        else:
            attention.register_buffer(key, value)


def protected_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if '.mlp.' in name or any('.self_attn.' + key + '.' in name for key in PROJECTIONS) or '.v16_' in name:
            continue
        if value.is_floating_point() and value.dtype != torch.bfloat16:
            raise AssertionError('Protected parameter precision changed: ' + name)
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def projection_bytes(out_features, in_features, selected, axis):
    if selected == 0:
        return out_features * in_features * 2
    if axis == 0:
        return ((out_features - selected) * in_features * 2
                + selected * math.ceil(in_features / 64) * 12 + out_features * 4)
    return (out_features * (in_features - selected) * 2
            + out_features * math.ceil(selected / 64) * 12 + in_features * 4)


def restore_checkpoint(path, device='cpu'):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('quantization_format') != FORMAT or saved.get('bits') != 1:
        raise ValueError('Not a V16 symmetric binary checkpoint')
    config = Qwen3Config.from_dict(saved['model_config'])
    config._attn_implementation = 'sdpa'
    model = Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    model.model.rotary_emb = Qwen3RotaryEmbedding(config)
    state = saved['state_dict']
    for i, layer in enumerate(model.model.layers):
        indices = state.get(f'model.layers.{i}.mlp.selected_indices')
        if indices is not None and indices.numel():
            layer.mlp = MixedMLP151(layer.mlp, indices.tolist(), bits=1)
        qk = state.get(f'model.layers.{i}.self_attn.v16_qk_indices')
        vo = state.get(f'model.layers.{i}.self_attn.v16_vo_indices')
        if qk is not None or vo is not None:
            originals = {name: getattr(layer.self_attn, name) for name in PROJECTIONS}
            install_attention(layer.self_attn, originals, set(qk.tolist()) if qk is not None else set(),
                              set(vo.tolist()) if vo is not None else set(), config)
    model.load_state_dict(state, strict=True)
    for name, value in saved.get('nonpersistent_buffers', {}).items():
        prefix, _, key = name.rpartition('.')
        module = model.get_submodule(prefix) if prefix else model
        if key not in module._non_persistent_buffers_set:
            raise ValueError('Unknown native buffer: ' + name)
        module._buffers[key] = value
    model.to(device)
    model.model.rotary_emb.original_inv_freq = model.model.rotary_emb.inv_freq
    return model
