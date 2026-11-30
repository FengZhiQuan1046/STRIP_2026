# STRIPv8 — Packed INT8 FFN Weights with Attention DEU Pruning

**Project** MediaTek_2026_LoRA

**Status** Reasoning and generation implementation. Full-scale evaluation is pending.

## 1. Compression scope

Train the standard rank-32 LoRA adapter on Q, K, V, O, Up, and Down in BF16.
After fine-tuning, freeze the adapter. Apply the STRIP backbone DEU pruning
procedure to Q, K, V, and O. Keep the full FFN intermediate width and quantize
the Up and Down backbone weights to INT8. Keep the Gate projection, RMSNorm,
residual stream, and LoRA at their existing precision.

Each 16-bit storage word holds two independently quantized INT8 weights.
A packed word is an integer container. FFN inference reads both weights
and preserves their distinct activation and output contributions. Relative
to BF16, the packed weight buffers use approximately half the bytes before
scale and padding overhead.

## 2. Pack the Up and Down weights along the intermediate axis

Write the FFN as

$$
F(x)=W_{\mathrm{down}}^{\mathrm{eff}}
\left[\operatorname{SiLU}(W_{\mathrm{gate}}x)
\odot W_{\mathrm{up}}^{\mathrm{eff}}x\right],
\qquad
W_a^{\mathrm{eff}}=W_a^0+\Delta W_a^{\mathrm{LoRA}}.
$$

Pair intermediate channels $(2j,2j+1)$. For Up, pack the two corresponding
rows at each input coordinate. For Down, pack the two corresponding columns
at each output coordinate. Use the same channel order in both projections.
For odd intermediate width, pad the final pair with a zero and ignore the
padded lane in the computation.

Use symmetric per-output-channel quantization for the initial implementation.
For a backbone weight $w$ in output channel $c$, with scale $s_c>0$,

$$
q=\operatorname{clip}(\operatorname{round}(w/s_c),-127,127),
\qquad \widehat w=s_c q.
$$

Pack $q_0$ in the low byte and $q_1$ in the high byte. In the following
pseudocode all bitwise operations use unsigned integers of sufficient width:

```text
packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8)
u0 = packed & 0xFF
u1 = (packed >> 8) & 0xFF
q0 = u0 if u0 < 128 else u0 - 256
q1 = u1 if u1 < 128 else u1 - 256
```

Packing and unpacking are exact for INT8 values. The Up lanes use the scales
of their respective intermediate output channels. The Down lanes share
the scale of the corresponding Down output channel. Use a positive
fallback scale for all-zero channels.

## 3. Calibrate Up and Down together

Use a held-out guide split and compare the complete FFN output against the
BF16 reference. Jointly consider Up and Down clipping or scales, starting
from max-absolute per-output-channel scales. Optimize the normalized output
reconstruction error over non-padding guide activations:

$$
\mathcal L_{\mathrm{FFN}}
=\frac{\sum_x\|F_{\mathrm{INT8}}(x)-F_{\mathrm{BF16}}(x)\|_2^2}
{\sum_x\|F_{\mathrm{BF16}}(x)\|_2^2+\epsilon}.
$$

An optional calibration variant redistributes scale between the two
projections. For a positive diagonal matrix $C$ over intermediate channels,

$$
W_{\mathrm{up}}^{\mathrm{eff}\prime}=C W_{\mathrm{up}}^{\mathrm{eff}},
\qquad
W_{\mathrm{down}}^{\mathrm{eff}\prime}
=W_{\mathrm{down}}^{\mathrm{eff}} C^{-1}.
$$

The diagonal scaling commutes with the elementwise Gate multiplication,
so the two transforms preserve the FFN function in exact arithmetic
before quantization. Apply the same scaling to the corresponding LoRA
factors if this variant is enabled. With per-output-channel Up quantization,
scaling an Up row can be absorbed into its quantizer scale, so the main
potential benefit is balancing channel magnitudes within the Down quantizer.
Bound the range of $C$ and compare against the identity on held-out
calibration examples.

## 4. Inference and accounting

Weights remain packed during inference. Use a weight-only kernel that
consumes the packed bytes, applies each lane's scale, and returns the
projection output in BF16. A reference implementation may unpack and
dequantize to verify arithmetic. Its timings and memory usage should be
reported separately from those of the packed inference path.

Compute each lane's Up response, apply its own Gate, and use the matching
Down weights to accumulate its contribution. Keep the original ordering
of the FFN and residual operations. Attention and RMSNorm consume the
same activation shapes and dtypes as in the BF16 reference. The logical
FFN width and both lanes' arithmetic remain present.

Report packed bytes, scales, padding, and fixed LoRA weights when computing
deployed storage. Measure peak inference memory and latency directly
because the packing format alone does not establish an inference speedup.

## 5. Evaluation

Compare the BF16 LoRA baseline, attention DEU pruning with BF16 FFN,
INT8 FFN with intact attention, and the combined method. Hold the attention
mask fixed when isolating the FFN quantization effect. Also compare
independent per-output-channel quantization with joint output calibration.
Verify the packed path against the unpacked INT8 reference, including
negative values and odd intermediate widths.

Report complete official-split task scores, FFN output reconstruction error,
deployed weight bytes, peak inference memory, and latency. Report attention
DEU retention and FFN weight precision as separate quantities.

## 6. Implementation contract

### 6.1 Integration and execution order

Use a separate runtime for STRIPv8. The reasoning entry point should train
ordinary LoRA, then pass the trained model and the guide, search, and official
loaders to the runtime. Freeze the model for this stage and run in evaluation
mode. Use the projection's frozen linear layer as the compression target and
retain its adapter wrapper. Preserve the original bias, if present, on the
replacement base layer. Validate that every attention block exposes Q, K,
V, and O and every FFN exposes Up, Gate, and Down. Detect unsupported module
layouts before replacing any projection.

For each task, run these steps:

1. Train rank-32 LoRA on the fit split. Evaluate the intact model once on the
   official split and keep the trained weights in memory.
2. Run the Ver6 backbone pruning search with its target pool restricted to
   Q/K/V/O. Reuse the same cohort selection, candidate ratios, and score
   tie-breaks. Tune the masks on the search split with BF16 FFNs. Freeze the
   resulting attention masks and evaluate the attention-only configuration.
3. Calibrate Up and Down with the selected attention masks active. Install
   the INT8 FFNs and evaluate the combined configuration. Temporarily
   restore the original attention layers to evaluate the FFN-only
   configuration using the same INT8 weights. Restore the selected
   configuration after the comparison.
4. Save task scores, selected predictions, calibration summaries, and
   deployment measurements. Keep adapters, candidate weights, and guide
   tensors in memory during the run.

Keep fit, guide, search, and official examples disjoint. The guide split
provides FFN activations. The search split is used for attention pruning
choices. Official scores are reported after choices are fixed. Use the same
seed, official examples, batch sizes, and decoding parameters across
configurations. For generation, preserve the task's decoded metric and
decoding settings.

### 6.2 Tensor layout and packed linear interface

Use PyTorch linear weight convention `[out_features, in_features]`.
Let `D` be the hidden width, `F` the FFN intermediate width, and
`P = (F + 1) // 2`. Leading activation dimensions are unchanged.

| Buffer | Shape | Type | Meaning |
|---|---|---|---|
| `up_words` | `[P, D]` | uint16 or int16 bit container | At `[p, i]`, lanes hold Up rows `2*p` and `2*p+1` |
| `up_scale` | `[F]` | float32 | One scale for each Up row |
| `down_words` | `[D, P]` | uint16 or int16 bit container | At `[o, p]`, lanes hold Down columns `2*p` and `2*p+1` |
| `down_scale` | `[D]` | float32 | One scale for each Down row |
| `original_width` | scalar | integer metadata | Unpadded FFN width `F` |

Register words, scales, and any bias as buffers. Keep them contiguous on the
projection's device. Preserve original input and output feature sizes for
callers. A signed int16 tensor can store the identical word bits. Promote
to int32 and mask with `0xFFFF` before unsigned-style extraction. Perform
packing using int32 temporaries before narrowing to the 16-bit container.
Convert each decoded INT8 lane back to a signed value before multiplying.
Apply zero padding after quantization so the padded lane is exactly zero.

For clipping ratio `a` and FP32 source weight `W`, implement:

```text
row_max = abs(W).amax(dim=1)
scale = where(row_max > 0, a * row_max / 127, 1)
Q = round(W / scale[:, None]).clamp(-127, 127).to(int8)

up_words   = pack(Q_up[0::2, :], Q_up[1::2, :])  # pad second input if needed
down_words = pack(Q_down[:, 0::2], Q_down[:, 1::2])
```

The reference implementation interleaves the decoded lanes along the packed
axis, crops to `F`, and reconstructs `Q.float() * scale[:, None]` before a
linear operation. Convert the projection output to the original activation
dtype and apply its bias in the same place as the dense reference. The LoRA
wrapper adds its update exactly once. Construct the base replacement before
installation so a failure leaves the original module usable.

The packed GPU path should read packed words by tile, unpack and scale the
tile in the kernel, accumulate the corresponding dot products, and write
BF16 output. Prefer FP32 accumulation. A backend consuming adjacent INT8
bytes can reuse the packed storage only if its required lane ordering and
strides match the format. Otherwise convert once at initialization or
supply an explicit packed kernel. Keep the reference path available for
correctness tests and label it clearly in benchmark output.

### 6.3 Default joint calibration algorithm

Begin with the clipping grid `[1.0, 0.995, 0.99, 0.98, 0.95]` for each
projection. Use one clipping ratio per projection and independent FP32
scales per output row. Leave inverse channel scaling disabled for the first
implementation. This makes the first result reproducible and isolates the
benefit of joint clipping.

Collect the BF16 FFN input after its input RMSNorm and its output before
residual addition. Exclude padding tokens. Cache a uniform subsample of up
to 2,048 token pairs per block using the run seed. Collect examples with
the fixed attention masks active and all FFNs still BF16. Store the pairs
on the host and transfer one block's data or token chunk at a time. Record
the actual token count. Reject an empty guide split.

For each FFN block:

1. Compute the Gate activation and the unchanged LoRA Up contribution for
   each cached input. Cache or stream these by token chunk.
2. For each Up clipping ratio, compute candidate intermediate activations
   using the original Gate, candidate quantized Up backbone, and its
   unchanged adapter.
3. For each Down clipping ratio, feed those intermediate activations to
   the candidate quantized Down backbone plus its unchanged adapter.
   Accumulate numerator and denominator of the normalized reconstruction
   error in FP32 across token chunks. Compute the denominator from the
   fixed reference targets.
4. Select the pair with lowest reconstruction error. Break ties by
   preferring the pair with larger Up ratio, then larger Down ratio.
   Pack only the winning pair. Report both selected ratios and the
   aggregate reconstruction error. Release the block's calibration buffers.

Use the same quantized arithmetic when scoring clipping candidates and
when producing the final packed model. Reuse the intermediate activations
for all Down candidates at a given Up ratio. Quantize each candidate one
block at a time to bound GPU memory. For independent calibration as a
control, use `a_up = a_down = 1.0` with the same guide and masks.

### 6.4 Verification and reporting checklist

- Bit-exact tests should check both byte lanes with values including
  `-127, -1, 0, 1, 127`, random INT8 tensors, and an odd FFN width.
  Confirm that unpacking restores the original quantized rows and columns.
- Compare packed versus unpacked INT8 projections and the complete FFN on
  the same inputs. For correctness, compare against an FP32 accumulation
  reference, allowing for expected BF16 rounding at the output boundary.
  Include nonzero LoRA weights to catch double application and compare
  against an explicit sum of the quantized backbone and adapter outputs.
- Confirm Gate and normalization parameters and tensor shapes are
  preserved. Verify that Q/K/V/O alone are selected for DEU pruning.
- Calculate FFN weight bytes from actual buffers. The expected packed
  Up/Down payload is `4 * D * P` bytes and their FP32 scale payload is
  `4 * (F + D)` bytes. Add padding, adapter and bias accounting where
  applicable, and report whether any BF16 shadow copies remain resident.
  The packed payload formula already includes the padded lanes.
- Benchmark the four configurations on identical device, batch size,
  sequence length, and dtype. Warm up first, synchronize around timed
  GPU measurements, and report median and p95 latency and peak allocated
  memory. Measure each deployed configuration independently so retained
  calibration buffers and other models do not contaminate peak memory.
- Keep one structured score record per evaluation. Include the task,
  configuration, sample count, attention DEU retention, FFN precision,
  reconstruction error, and measured bytes. If a packed kernel is
  unavailable, report reference-path results as such.

## 7. Task-specific LoRA recovery after FFN quantization

After the clipping ratios are finalized, keep the packed INT8 backbone
buffers and their scales fixed. Run recovery with the selected attention
DEU masks and the packed Up and Down paths active. Gate, RMSNorm, the task
head, attention adapters, and all other parameters remain frozen. Train
the Up and Down adapters jointly so the Down adapter sees the intermediate
activations produced by quantized Up and the original Gate.

### 7.1 Adapter modes

- **Continue the existing adapter (default).** Start from the trained
  rank-32 Up and Down LoRA factors. Unfreeze only these factors and use a
  fresh recovery optimizer. This keeps the deployed rank and adapter
  parameter count fixed.
- **Add a recovery adapter.** Freeze the trained rank-32 factors and add
  a BF16 recovery branch to each Up and Down projection. Start with rank 4
  and set the scale to `alpha_rec / rank_rec` with `alpha_rec = rank_rec`.
  Randomly initialize `A_rec` with a seeded small Gaussian and initialize
  `B_rec` to zero so adding the branch preserves the initial INT8 model
  output. Use rank 8 as a separate comparison if needed.

For a projection \(m\), use the following forward pass in the independent
branch mode:

$$
y_m(x)=\operatorname{Linear}_{\mathrm{INT8}}(x;W_m^0,b_m)
+\frac{\alpha}{r} B_m(A_m x)
+\frac{\alpha_{\mathrm{rec}}}{r_{\mathrm{rec}}}
 B_m^{\mathrm{rec}}(A_m^{\mathrm{rec}}x).
$$

In the continuation mode, update the existing \(A_m,B_m\) and omit the
recovery term. For Up, add the adapter contributions before multiplying
by the Gate. For Down, pass the gated intermediate activation to both the
packed backbone and adapter branch. Apply projection bias only in the
backbone term. Compute each adapter as two low-rank operations. The packed
backbone stays in INT8 and the adapter forward uses BF16.

### 7.2 Recovery training and selection

1. Save the official score of the quantized model before recovery and
   record its search-set score. Keep the pre-recovery adapter tensors in
   memory for rollback. Use fit examples for recovery and reserve the search
   split for model selection.
2. As starting defaults, run up to 100 optimizer updates with AdamW,
   learning rate `2e-5`, and zero weight decay. Count actual optimizer
   updates after accumulation. Optimize the task loss, using classification
   cross-entropy for reasoning and response-token negative log-likelihood
   for generation. Evaluate the search split every 25 updates and keep
   the best adapter tensors in memory, including the update-zero baseline
   as a candidate. Break ties in favor of the earlier candidate.
3. An optional reconstruction objective adds the normalized FFN output
   error from Section 3 to the task loss. Use a frozen BF16 FFN with the
   original task adapters as the teacher. Feed teacher and student the
   same current FFN input, apply the original Gate in both, and stop
   gradients through the teacher. Average the error over supervised
   FFN blocks and non-padding tokens. Use a configurable coefficient,
   with zero as the default. Release any BF16 teacher shadows before
   measuring deployed storage, inference memory, or latency.
4. Restore the search-selected recovery weights and evaluate the complete
   official split. Use the same attention masks, INT8 buffers, scales,
   decoding settings, and official examples as the pre-recovery run.

The packed linear path used during recovery must propagate gradients with
respect to its activation input, including through Down to Up. It does
not need gradients for the packed weights or scales. A differentiable
unpack-and-dequantize reference path can be used for recovery if the
deployed kernel is inference-only. Verify equivalent outputs before
switching back to the packed inference kernel.

### 7.3 Acceptance tests and reporting

- Check that the zero-initialized independent branch reproduces
  pre-recovery output and that only the designated LoRA factors receive
  parameter gradients. Confirm packed words and scales remain unchanged.
- Report full official accuracy before and after recovery alongside the
  BF16 FFN reference with identical attention masks. Report recovery mode,
  rank, selected update, and adapter bytes. Measure deployed latency with
  all active adapter branches included.
- Keep only the chosen configuration's predictions and summary scores on
  disk. Adapter snapshots and teacher weights remain in memory during the
  experiment.

## 8. Run the reference implementation

The version-specific runtime, packing code, Triton kernel, and generation
entry point are in `stripv8_runtime.py`, `stripv8_packed.py`,
`stripv8_triton.py`, and `stripv8_generation.py`. The shared runners handle
data loading and initial LoRA training. Both Python entry points accept
`--mode stripv8`.

```bash
GPU_ID=1 bash cmd/stripv8_reasoning/run.sh
GPU_ID=0 bash cmd/stripv8_generation/run.sh
```

The native attention basis follows the Ver6 cohort and retention search.
The packed backend defaults to `auto`, which selects Triton on a supported
CUDA device and the unpacked reference elsewhere. Use
`--stripv8_backend reference` to verify the reference path explicitly.
Recovery uses the differentiable reference for gradient-enabled forwards
and the configured inference backend for search and official evaluation.

Use `--stripv8_recovery_steps 0` to retain the quantized model as is,
`--stripv8_recovery_rank 4` to select an independent branch, and
`--stripv8_reconstruction_weight 0.1` to enable FFN reconstruction during
recovery. Use `--stripv8_no_joint_clipping` for the independent quantization
control. The optional inverse channel scaling in Section 3 is reserved
for a follow-up experiment.

Evaluation records go under `logs/stripv8`. The selected predictions,
comparison scores, calibration errors, storage, and CUDA measurements go
under `outputs/stripv8`. The latency measurement times a fixed official
batch forward with cache disabled. Decoded generation scores are evaluated
separately on the official split.
