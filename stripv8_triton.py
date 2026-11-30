"""Inference-only Triton implementation of STRIPv8 packed linear."""
import torch
import triton
import triton.language as tl


@triton.jit
def _linear(X, W, S, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            AXIS: tl.constexpr, HAS_BIAS: tl.constexpr, BM: tl.constexpr,
            BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, BK)
    scale = tl.load(S + n, n < N, 0)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + lanes
        x = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0)
        if AXIS == 0:
            offset = (n[None, :] // 2) * K + k[:, None]
            shift = (n[None, :] % 2) * 8
        else:
            offset = n[None, :] * tl.cdiv(K, 2) + k[:, None] // 2
            shift = (k[:, None] % 2) * 8
        words = tl.load(W + offset, (k[:, None] < K) & (n[None, :] < N), 0).to(tl.int32)
        quantized = ((words >> shift) & 255).to(tl.int8)
        weight = (quantized.to(tl.float32) * scale[None, :]).to(x.dtype)
        accumulator = tl.dot(x, weight, accumulator, input_precision='ieee')
    if HAS_BIAS:
        accumulator += tl.load(Bias + n, n < N, 0)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], accumulator, (m[:, None] < M) & (n[None, :] < N))


def packed_linear(x, words, scale, bias, width, axis):
    shape = (*x.shape[:-1], width)
    x = x.reshape(-1, x.shape[-1]).contiguous()
    output = torch.empty(shape, device=x.device, dtype=x.dtype)
    if x.shape[0]:
        grid = (triton.cdiv(x.shape[0], 16), triton.cdiv(width, 32))
        _linear[grid](x, words, scale, bias if bias is not None else scale, output,
                      x.shape[0], width, x.shape[1], axis, bias is not None, 16, 32, 32)
    return output
