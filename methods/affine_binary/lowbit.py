"""Version-local affine binary MLP, storage accounting and checkpoint loading."""
import torch
from core.lowbit_affine import PackedAffineBinaryLinear, packed_affine_binary_bytes
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv11.stripv11_layers import tensor_bytes

FORMAT = 'affine_binary_fp32_scale_offset_v1'


class MixedAffineBinaryMLP(MixedMLP151):
    def __init__(self, source, indices, group_size=64, bits=1):
        if bits != 1:
            raise ValueError('Affine binary prototype uses one sign bit and FP32 group scales/offsets')
        super().__init__(source, indices, group_size=group_size, bits=1)
        self.quantization_format = FORMAT
        if self.int2_count:
            ids = self.selected_indices.long()
            self.int2_gate = PackedAffineBinaryLinear(source.gate_proj.weight[ids], group_size)
            self.int2_up = PackedAffineBinaryLinear(source.up_proj.weight[ids], group_size)
            self.int2_down = PackedAffineBinaryLinear(source.down_proj.weight[:, ids], group_size)


def savings_table(source, group_size=64, bits=1):
    """Packed-weight saving before original-index buffers, matching V15.5 API."""
    if bits != 1:
        raise ValueError('Only affine binary storage is supported')
    if any(getattr(source, name).bias is not None for name in ('gate_proj', 'up_proj', 'down_proj')):
        raise ValueError('Expected bias-free Qwen3 MLP projections')
    if any(getattr(source, name).weight.dtype != torch.bfloat16 for name in ('gate_proj', 'up_proj', 'down_proj')):
        raise ValueError('Expected original BF16 source weights')
    h, m = source.up_proj.in_features, source.up_proj.out_features
    original = tensor_bytes(source)
    return [0] + [original - (
        6 * h * (m - k)
        + 2 * packed_affine_binary_bytes(k, h, group_size)
        + packed_affine_binary_bytes(h, k, group_size)
    ) for k in range(1, m + 1)]


def restore_checkpoint(path, device='cpu'):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('quantization_format') != FORMAT or saved.get('bits') != 1:
        raise ValueError('Not a Affine binary prototype affine-binary checkpoint')
    config = Qwen3Config.from_dict(saved['model_config'])
    config._attn_implementation = 'sdpa'
    model = Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
    model.model.rotary_emb = Qwen3RotaryEmbedding(config)
    for i, layer in enumerate(model.model.layers):
        indices = saved['state_dict'].get(f'model.layers.{i}.mlp.selected_indices')
        if indices is not None and indices.numel():
            layer.mlp = MixedAffineBinaryMLP(layer.mlp, indices.tolist(), saved.get('group_size', 64))
    model.load_state_dict(saved['state_dict'], strict=True)
    for name, value in saved.get('nonpersistent_buffers', {}).items():
        prefix, _, key = name.rpartition('.')
        module = model.get_submodule(prefix) if prefix else model
        if key not in module._non_persistent_buffers_set:
            raise ValueError('Unknown runtime buffer: ' + name)
        module._buffers[key] = value
    model.to(device)
    model.model.rotary_emb.original_inv_freq = model.model.rotary_emb.inv_freq
    return model
