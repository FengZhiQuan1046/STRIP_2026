"""STRIPv8 packed INT8 weight-only projections."""
import torch
from torch import nn
from torch.nn import functional as F


def quantize(weight, clip):
    weight = weight.float()
    scale = weight.abs().amax(1) * (clip / 127)
    scale = torch.where(scale > 0, scale, 1.0)
    return (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale


def pack(values, axis):
    values = values.movedim(axis, -1)
    if values.size(-1) % 2:
        values = F.pad(values, (0, 1))
    values = values.to(torch.int32)
    words = (values[..., ::2] & 255) | ((values[..., 1::2] & 255) << 8)
    return words.to(torch.int16).movedim(-1, axis).contiguous()


def unpack(words, axis, width):
    words = words.movedim(axis, -1).to(torch.int32) & 65535
    lanes = torch.stack((words & 255, (words >> 8) & 255), dim=-1)
    return lanes.flatten(-2)[..., :width].to(torch.int8).movedim(-1, axis)


def reference_linear(x, quantized, scale, bias):
    weight = (quantized.float() * scale[:, None]).to(x.dtype)
    return F.linear(x, weight, bias)


class PackedLinear(nn.Module):
    def __init__(self, values, scale, axis, bias, backend):
        super().__init__()
        self.out_features, self.in_features = values.shape
        self.axis, self.backend = axis, backend
        self.register_buffer('words', pack(values, axis))
        self.register_buffer('scale', scale)
        self.register_buffer('bias', bias)

    def forward(self, x):
        if self.backend == 'triton' and not torch.is_grad_enabled():
            from stripv8_triton import packed_linear
            return packed_linear(x, self.words, self.scale, self.bias, self.out_features, self.axis)
        values = unpack(self.words, self.axis, (self.out_features, self.in_features)[self.axis])
        return reference_linear(x, values, self.scale, self.bias)


class PackedLoRA(nn.Module):
    def __init__(self, base, original, recovery_rank, generator):
        super().__init__()
        self.base_layer = base
        self.a = original.lora_A['LORA']
        self.b = original.lora_B['LORA']
        self.scaling = original.scaling['LORA']
        self.in_features, self.out_features = base.in_features, base.out_features
        self.recovery_rank = recovery_rank
        if recovery_rank:
            options = dict(device=self.a.weight.device, dtype=self.a.weight.dtype, bias=False)
            self.recovery_a = nn.Linear(self.in_features, recovery_rank, **options)
            self.recovery_b = nn.Linear(recovery_rank, self.out_features, **options)
            with torch.no_grad():
                initial = torch.randn(self.recovery_a.weight.shape, generator=generator)
                self.recovery_a.weight.copy_(initial * 0.01)
                self.recovery_b.weight.zero_()

    def forward(self, x):
        output = self.base_layer(x)
        inputs = x.to(self.a.weight.dtype)
        update = self.b(self.a(inputs)) * self.scaling
        if self.recovery_rank:
            update = update + self.recovery_b(self.recovery_a(inputs))
        return (output + update).to(x.dtype)

    def recovery_parameters(self):
        if self.recovery_rank:
            return (*self.recovery_a.parameters(), *self.recovery_b.parameters())
        return (*self.a.parameters(), *self.b.parameters())
