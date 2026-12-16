# STRIPv11 GPU acceleration prototype

This directory contains opt-in Triton kernels and adapters. Existing experiments continue to use their original implementation.

## Implemented operations

- Fused packed INT4 unpacking, groupwise dequantization and BF16/FP16 GEMM.
- Compatibility with the original UINT8 two-nibble format, signed code offset 8 and FP32 scales.
- Independent handling of the padded input tail.
- Concatenated Gate and Up GEMM within each precision branch.
- Fused SiLU and elementwise multiplication, retaining activation-dtype rounding after SiLU.
- Separate BF16 and INT4 branches, followed by the original output addition.

The kernel reconstructs weight tiles inside the GEMM. It avoids allocating a complete dequantized weight matrix. Accumulation uses FP32, with BF16 or FP16 inputs and outputs.

## Usage

Run from the repository root using an environment with PyTorch, Triton and CUDA.

    python -m accel.check --device 0
    python -m accel.check --device 0 --qwen4b-shapes
    python -m accel.check --device 0 --benchmark

The optional benchmark measures a small synthetic MLP. For deployment decisions, use the intended model shapes, batch sizes and sequence lengths on an otherwise idle GPU. Compilation and packing occur before timed calls. Shared-GPU timings cannot establish an isolated speedup.

For a single original PackedW4Linear instance:

    from accel.w4a16 import Linear
    accelerated = Linear(original_packed_linear)
    output = accelerated(cuda_bf16_input)

For an original SplitPrecisionMLP instance:

    from accel.split_mlp import SplitMLP
    accelerated = SplitMLP(original_split_mlp)
    output = accelerated(cuda_bf16_input)

Construct these adapters after the source module has been moved to the intended CUDA device. Both adapters clone their persistent source tensors. They do not replace modules in the source model. Holding both versions simultaneously uses additional memory.

## Limits

This is an inference prototype with a fixed tile configuration. It has no autograd implementation, production autotuning or fused final branch addition. The MLP adapter supports SiLU and bias-free Gate/Up projections, as used by the target Qwen3 models. Standalone linear inputs must be BF16 or FP16 CUDA tensors with matching devices. Scales and packed buffers must be contiguous.

The GEMM uses dequantized BF16/FP16 tiles with Tensor Core dot products. Native FP4 arithmetic would require a different quantization format and separate accuracy validation. Kernel performance depends on workload shape. Large prefill batches may favor other kernels.

The correct comparison for this prototype is the original packed V11 reference. Bitwise equality is not promised for every shape because GEMM reduction order and fused activation evaluation may differ.
