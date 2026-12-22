"""Optional binary weights with FP32 scale and weight offset per input group."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from core.lowbit import PackedLowBitLinear


def packed_affine_binary_bytes(out_features, in_features, group_size=64):
    """Registered tensor bytes: packed signs, FP32 scales and FP32 offsets."""
    if out_features < 0 or in_features < 1 or group_size < 8 or group_size % 8:
        raise ValueError('Invalid affine binary storage geometry')
    groups = math.ceil(in_features / group_size)
    return out_features * groups * (group_size // 8 + 8)


class PackedAffineBinaryLinear(PackedLowBitLinear):
    """Reconstruct each weight as offset + scale * sign; no output bias.

    Subclassing keeps the existing frozen-packed input-gradient wrapper usable.
    Existing packed formats and checkpoint loaders remain separate.
    """
    def __init__(self, weight, group_size=64):
        nn.Module.__init__(self)
        if weight.ndim != 2 or weight.shape[1] < 1 or group_size < 8 or group_size % 8:
            raise ValueError('Expected a matrix and a group size divisible by eight')
        self.bits = 1
        self.group_size = group_size
        self.out_features, self.in_features = weight.shape
        groups = math.ceil(self.in_features / group_size)
        blocks = F.pad(weight.detach().float(), (0, groups * group_size - self.in_features))
        blocks = blocks.reshape(self.out_features, groups, group_size)
        valid = torch.arange(groups * group_size, device=weight.device).reshape(groups, group_size) < self.in_features
        counts = valid.sum(-1).float()
        offsets = blocks.sum(-1) / counts
        centered = (blocks - offsets.unsqueeze(-1)).masked_fill(~valid, 0)
        scales = centered.abs().sum(-1) / counts
        if not torch.isfinite(offsets).all() or not torch.isfinite(scales).all():
            raise ValueError('Affine binary weights must be finite')
        codes = (centered >= 0).to(torch.uint8)
        packed = codes[..., ::8].clone()
        for shift in range(1, 8):
            packed |= codes[..., shift::8] << shift
        self.register_buffer('packed', packed.contiguous())
        self.register_buffer('scales', scales.contiguous())
        self.register_buffer('offsets', offsets.contiguous())

    def weight(self, dtype=None):
        codes = torch.stack([(self.packed >> shift) & 1 for shift in range(8)], -1).flatten(-2)
        values = (codes.float() * 2 - 1) * self.scales.unsqueeze(-1) + self.offsets.unsqueeze(-1)
        values = values.flatten(1)[:, :self.in_features]
        return values if dtype is None else values.to(dtype)

    def forward(self, x):
        if x.is_cuda:
            from accel.lowbit_affine import linear
            return linear(x, self.packed, self.scales, self.offsets, self.in_features, self.group_size)
        return F.linear(x, self.weight(x.dtype))

    def storage_bytes(self):
        return sum(value.numel() * value.element_size() for value in self.buffers())
