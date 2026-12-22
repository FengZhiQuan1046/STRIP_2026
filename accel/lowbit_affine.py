"""Fused binary dequantization with FP32 group offsets and BF16/FP16 GEMM."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _gemm(X, W, S, O, Y, M, N: tl.constexpr, K: tl.constexpr,
          G: tl.constexpr, GROUPS: tl.constexpr,
          BM: tl.constexpr = 16, BN: tl.constexpr = 32, BK: tl.constexpr = 64):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tr.cdiv(K, BK)):
        k = start * BK + kk
        valid = (n[None, :] < N) & (k[:, None] < K)
        x = tl.load(X + m[:, None] * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0)
        packed = tl.load(W + n[None, :] * (GROUPS * G // 8) + k[:, None] // 8, valid, 0)
        codes = (packed >> (k[:, None] % 8)) & 1
        scale = tl.load(S + n[None, :] * GROUPS + k[:, None] // G, valid, 0)
        offset = tl.load(O + n[None, :] * GROUPS + k[:, None] // G, valid, 0)
        weight = (codes.to(tl.float32) * 2 - 1) * scale + offset
        acc += tl.dot(x, weight.to(x.dtype))
    tl.store(Y + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def linear(x, packed, scales, offsets, in_features, group_size):
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError('CUDA BF16/FP16 activations required')
    if group_size < 8 or group_size % 8 or x.shape[-1] != in_features:
        raise ValueError('Invalid affine binary linear configuration')
    n, groups = scales.shape
    if (packed.shape != (n, groups, group_size // 8) or offsets.shape != scales.shape
            or groups != tr.cdiv(in_features, group_size) or packed.dtype != torch.uint8
            or scales.dtype != torch.float32 or offsets.dtype != torch.float32
            or any(value.device != x.device or not value.is_contiguous() for value in (packed, scales, offsets))):
        raise ValueError('Invalid packed signs, scales or offsets')
    flat = x.reshape(-1, in_features).contiguous()
    out = torch.empty((len(flat), n), device=x.device, dtype=x.dtype)
    if flat.numel() and n:
        with torch.cuda.device(x.device):
            _gemm[(tr.cdiv(len(flat), 16), tr.cdiv(n, 32))](
                flat, packed, scales, offsets, out, len(flat), n, in_features, group_size, groups)
    return out.reshape(*x.shape[:-1], n)
