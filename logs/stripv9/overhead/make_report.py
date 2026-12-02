"""Consolidate ver9 measurements and describe the fit-only and quantized paths."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VARIANTS = ['bf16_plain', 'bf16_lora', 'bf16_matched_adapter', 'mlp_fp8_all', 'v9_quantized']
LABELS = {'bf16_plain': '原始 BF16', 'bf16_lora': 'ver9 fit-only／repo LoRA',
          'bf16_matched_adapter': 'BF16 matched adapter',
          'mlp_fp8_all': 'E4M3FN Gate/Up/Down', 'v9_quantized': 'ver9 shared-exponent Gate/Up/Down'}
GiB = 2**30


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    lines = ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
    lines.extend('| '+' | '.join(str(value) for value in row)+' |' for row in rows)
    return '\n'.join(lines)


def boundary(name):
    return (name.endswith('.self_attn') or name.endswith('.mlp') or name.endswith('layernorm') or
            name in ('model.norm', 'model.embed_tokens', 'lm_head', 'model.rotary_emb'))


def gather(data):
    inference, training, decode, modules, groups, flops = [], [], [], [], [], []
    for variant, result in data.items():
        for row in result['inference']:
            inference.append(dict(variant=variant, batch=row['batch'], sequence=row['sequence'],
                gpu_median_ms=row['gpu_ms']['median'], gpu_p95_ms=row['gpu_ms']['p95'],
                wall_median_ms=row['wall_ms']['median'], wall_stdev_ms=row['wall_ms']['stdev'],
                model_storage_GiB=result['info']['model_storage_bytes']/GiB,
                baseline_allocated_GiB=row['baseline_allocated_bytes']/GiB,
                peak_allocated_GiB=row['peak_allocated_bytes']/GiB,
                incremental_peak_GiB=row['incremental_peak_bytes']/GiB,
                reserved_GiB=row['reserved_bytes']/GiB, tokens_per_second=row['tokens_per_second']))
        for row in result['training']:
            training.append(dict(variant=variant, scope=row['scope'], batch=row['batch'], sequence=row['sequence'],
                trainable_values=row['trainable_values'], optimizer_state_GiB=row['optimizer_state_bytes']/GiB,
                gradient_GiB=row['samples'][0]['gradient_bytes']/GiB,
                forward_ms=row['metrics']['forward_ms']['median'], backward_ms=row['metrics']['backward_ms']['median'],
                optimizer_ms=row['metrics']['optimizer_ms']['median'], total_gpu_ms=row['metrics']['total_gpu_ms']['median'],
                wall_ms=row['metrics']['wall_ms']['median'], wall_p95_ms=row['metrics']['wall_ms']['p95'],
                peak_allocated_GiB=row['peak_allocated_bytes']/GiB))
        for row in result['decode']:
            decode.append(dict(variant=variant, context=row['context'],
                median_ms_per_token=row['gpu_ms_per_token']['median'], p95_ms_per_token=row['gpu_ms_per_token']['p95'],
                tokens_per_second=1000/row['gpu_ms_per_token']['median'],
                peak_allocated_GiB=max(item['peak_bytes'] for item in row['memory'])/GiB,
                initial_cache_allocated_GiB=row['memory'][0]['baseline_with_cache_bytes']/GiB))
        for profile in result['instrumented']:
            sequence, scope = profile['sequence'], profile['scope']
            stem = f'{variant}_s{sequence}_{scope}'
            rows = read_csv(HERE/f'{stem}_modules.csv')
            isolated_path = HERE/f'{stem}_isolated.csv'
            isolated = {r['name']: r for r in read_csv(isolated_path)} if isolated_path.exists() else {}
            kernel_path = HERE/f'{stem}_module_kernel_attribution.csv'
            kernels = {r['name']: r for r in read_csv(kernel_path)} if kernel_path.exists() else {}
            for row in rows:
                iso, kernel = isolated.get(row['name'], {}), kernels.get(row['name'], {})
                modules.append(dict(variant=variant, sequence=sequence, scope=scope, **row,
                    isolated_forward_median_ms=iso.get('median_gpu_ms', ''),
                    isolated_forward_p95_ms=iso.get('p95_gpu_ms', ''),
                    isolated_incremental_peak_bytes=iso.get('incremental_peak_bytes', ''),
                    profiler_forward_kernel_busy_us=kernel.get('forward_kernel_busy_us', ''),
                    profiler_backward_kernel_busy_us=kernel.get('backward_kernel_busy_us', ''),
                    profiler_exclusive_backward_kernel_us=kernel.get('exclusive_backward_kernel_us', '')))
            for category in ('Attention', 'MLP', 'Norm', 'Embedding', 'LM_head', 'RoPE'):
                selected = [r for r in rows if r['group']==category and boundary(r['name'])]
                isos = [isolated[r['name']] for r in selected if r['name'] in isolated]
                events = [kernels[r['name']] for r in selected if r['name'] in kernels]
                groups.append(dict(variant=variant, sequence=sequence, scope=scope, group=category,
                    module_count=len(selected), storage_GiB=sum(int(r['static_storage_bytes']) for r in selected)/GiB,
                    forward_matmul_attention_flops=sum(int(r['corrected_forward_matmul_attention_flops']) for r in selected),
                    backward_matmul_attention_flops=sum(int(r['dispatch_backward_matmul_attention_flops']) for r in selected),
                    estimated_elementwise_flops=sum(int(r['estimated_elementwise_forward_flops']) for r in selected),
                    isolated_forward_sum_ms=sum(float(r['median_gpu_ms']) for r in isos) if isos else '',
                    isolated_incremental_peak_max_bytes=max(int(r['incremental_peak_bytes']) for r in isos) if isos else '',
                    forward_kernel_busy_ms=sum(float(r['forward_kernel_busy_us']) for r in events)/1000 if events else '',
                    backward_kernel_busy_ms=sum(float(r['backward_kernel_busy_us']) for r in events)/1000 if events else ''))
            flops.append(dict(variant=variant, sequence=sequence, scope=scope,
                forward_flops=profile['forward_matmul_attention_flops'],
                backward_flops=profile['forward_backward_matmul_attention_flops']-profile['forward_matmul_attention_flops'],
                forward_backward_flops=profile['forward_backward_matmul_attention_flops'],
                unique_saved_nonpersistent_bytes=profile['unique_saved_activation_storage_bytes']))
    collections = dict(inference_summary=inference, training_summary=training, decode_summary=decode,
                       module_metrics=modules, group_metrics=groups, flops_summary=flops)
    for name, rows in collections.items():
        write_csv(name+'.csv', rows)
    return collections


def analytical(data, module_rows):
    rows = []
    D, F, K, L, rank = 4096, 14336, 1024, 32, 32
    attention_values = L*(2*D*D+2*D*K)
    up_down_values = L*2*D*F
    attention_coefficient = 4*D*L
    for variant, result in data.items():
        measured = next(p['forward_matmul_attention_flops'] for p in result['instrumented']
                        if p['scope']=='inference' and p['sequence']==128)
        delta_values = 0 if variant=='bf16_plain' else attention_values
        if variant=='bf16_lora':
            delta_values += up_down_values
        constant = 2*rank*delta_values
        linear_per_token = (measured-constant-attention_coefficient*128**2)/128
        packed_values = sum(int(r['logical_leaf_matmul_flops'])//256 for r in module_rows
                            if r['variant']==variant and r['scope']=='inference' and
                            r['sequence']==128 and r['type']=='PackedLinear')
        for batch, sequence, kv, mode in ((1,128,128,'prefill'), (1,512,512,'prefill'),
                (4,128,128,'prefill'), (1,2048,2048,'prefill'), (1,1,129,'decode_after_128'), (1,1,513,'decode_after_512')):
            tokens = batch*sequence
            rows.append(dict(variant=variant, batch=batch, sequence=sequence, kv_length=kv, mode=mode,
                logical_forward_flops=int(linear_per_token*tokens+constant+attention_coefficient*batch*sequence*kv),
                delta_weight_materialization_flops=constant, packed_logical_flops=2*tokens*packed_values,
                packed_padded_matmul_flops=2*math.ceil(tokens/16)*16*packed_values,
                decoded_weight_lane_evaluations=math.ceil(tokens/16)*packed_values,
                scale_multiplications=math.ceil(tokens/16)*packed_values))
    write_csv('analytical_workloads.csv', rows)
    return rows


def plots(collections):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/stripv9-overhead-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names = ['BF16', 'ver9 fit-only\nrepo LoRA', 'BF16 matched\nadapter', 'FP8 all MLP\nE4M3FN', 'ver9 quantized\nshared exponent']
    colors = ['#7b8794', '#5c6bc0', '#288c9b', '#da9947', '#ad5876']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, sequence in zip(axes[:2], (128,512)):
        rows = [next(r for r in collections['inference_summary'] if r['variant']==v and r['batch']==1 and r['sequence']==sequence) for v in VARIANTS]
        ax.bar(names, [r['gpu_median_ms'] for r in rows], color=colors)
        ax.set_title(f'Prefill B=1 S={sequence}')
        ax.set_ylabel('Forward latency (ms)')
        ax.tick_params(axis='x', labelsize=8)
    rows = [next(r for r in collections['inference_summary'] if r['variant']==v and r['batch']==1 and r['sequence']==512) for v in VARIANTS]
    axes[2].bar(names, [r['peak_allocated_GiB'] for r in rows], color=colors)
    axes[2].set_title('Peak allocated B=1 S=512')
    axes[2].set_ylabel('GiB')
    axes[2].tick_params(axis='x', labelsize=8)
    fig.tight_layout()
    fig.savefig(HERE/'inference_comparison.png', dpi=180)
    plt.close(fig)
    rows = [next(r for r in collections['training_summary'] if r['variant']==v and r['scope']=='recovery' and r['batch']==1 and r['sequence']==128) for v in VARIANTS[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bottom = np.zeros(len(rows))
    positions = np.arange(len(rows))
    for field, label, color in (('forward_ms','Forward','#547aa5'), ('backward_ms','Backward','#a0bdd2'), ('optimizer_ms','AdamW','#d7a958')):
        values = np.array([r[field] for r in rows])
        axes[0].bar(positions, values, bottom=bottom, color=color, label=label)
        bottom += values
    axes[0].set_xticks(positions, names[1:], fontsize=8)
    axes[0].legend()
    axes[0].set_ylabel('Median component time (ms)')
    axes[0].set_title('Up/Down LoRA scope B=1 S=128')
    axes[1].bar(names[1:], [r['peak_allocated_GiB'] for r in rows], color=colors[1:])
    axes[1].set_ylabel('Peak allocated GiB')
    axes[1].tick_params(axis='x', labelsize=8)
    fig.tight_layout()
    fig.savefig(HERE/'training_comparison.png', dpi=180)
    plt.close(fig)


def validate(data, collections):
    checks = []
    for variant, result in data.items():
        assert len(result['inference'])==4 and len(result['decode'])==2
        expected = 6 if variant in ('bf16_plain','bf16_lora') else 3
        assert len(result['training'])==expected
        for row in result['inference']:
            assert len(row['gpu_ms']['samples'])==12
            assert row['peak_allocated_bytes']>=result['info']['model_storage_bytes']
            assert all(value>0 and math.isfinite(value) for value in row['gpu_ms']['samples'])
        for row in result['training']:
            assert len(row['samples'])==5 and all(math.isfinite(s['loss']) for s in row['samples'])
        for profile in result['instrumented']:
            grouped = sum(r['forward_matmul_attention_flops'] for r in collections['group_metrics']
                          if r['variant']==variant and r['sequence']==profile['sequence'] and r['scope']==profile['scope'])
            assert grouped==profile['forward_matmul_attention_flops'], (variant, profile['scope'])
        checks.append(dict(variant=variant, inference_cases=4, decode_cases=2, training_cases=expected, passed=True))
    # Both formats store the same three matrices with the same buffer sizes and adapter shapes.
    assert data['v9_quantized']['info']['model_storage_bytes']==data['mlp_fp8_all']['info']['model_storage_bytes']
    for sequence in (128,512):
        quantities = [next(p['forward_matmul_attention_flops'] for p in data[v]['instrumented']
                          if p['sequence']==sequence and p['scope']=='inference') for v in ('v9_quantized','mlp_fp8_all')]
        assert quantities[0]==quantities[1]
    hashes = json.loads((HERE/'measurement_source_sha256.json').read_text())
    for relative, expected in hashes.items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected, relative
    traces = json.loads((HERE/'trace_validation.json').read_text()); assert len(traces)==9
    status = json.loads((HERE/'run_status.json').read_text()); assert all(r['returncode']==0 for r in status)
    result = dict(success=True, variants=checks, module_rows=len(collections['module_metrics']),
                  actual_kernel_traces=9, flops_group_conservation=True,
                  matched_storage_and_logical_flops=True, measurement_source_hashes_verified=True)
    (HERE/'validation.json').write_text(json.dumps(result, indent=2))


def report(data, c, workloads):
    env = json.loads((HERE/'environment.json').read_text())
    inf, train, dec, modules, groups, flops = (c[name] for name in ('inference_summary','training_summary','decode_summary','module_metrics','group_metrics','flops_summary'))
    def forward(variant, sequence=128):
        return next(r for r in inf if r['variant']==variant and r['batch']==1 and r['sequence']==sequence)
    def step(variant):
        return next(r for r in train if r['variant']==variant and r['scope']=='recovery' and r['batch']==1 and r['sequence']==128)
    shared, fp8, matched = forward('v9_quantized'), forward('mlp_fp8_all'), forward('bf16_matched_adapter')
    shared_train, fp8_train, matched_train = step('v9_quantized'), step('mlp_fp8_all'), step('bf16_matched_adapter')
    sections = []
    add = sections.append
    add('# STRIPv9 GPU1 overhead 實測報告\n')
    add('## ver9 對應與量測範圍\n')
    add('目前標準 ver9 reasoning／generation 入口為 BF16 LoRA fit 與評估後結束。這次將該路徑標為 **bf16_lora／ver9 fit-only**。**v9_quantized** 是明確呼叫 Gate／Up／Down 共享 exponent 量化與 recovery 計算的實驗路徑。兩者分開呈現，讀取 GPU2 的標準 reasoning run 時應對照 fit-only 組。\n')
    add('本次沿用前次工作負載，以同一份 pretrained Llama-3-8B causal LM、rank-32 adapters、synthetic tokens、SDPA 和固定 shapes 衡量 overhead。GPU2 reasoning 使用 sequence-classification head，因此本報告的 causal LM latency、loss 與全部 token logits 工作量，需按此差異解讀。所有組別皆使用完整 Attention。\n')
    add(f"B=1、S=128 時，共享 exponent 的 forward 為 **{shared['gpu_median_ms']:.3f} ms**，FP8 E4M3FN 全 MLP 為 **{fp8['gpu_median_ms']:.3f} ms**，兩者比值為 **{shared['gpu_median_ms']/fp8['gpu_median_ms']:.3f}×**。兩種格式量化相同的三個 projection，靜態 storage 均為 **{shared['model_storage_GiB']:.3f} GiB**。\n")
    add(f"相對 matched BF16 adapter，共享 exponent forward 為 **{shared['gpu_median_ms']/matched['gpu_median_ms']:.3f}×**，推論 peak 由 **{matched['peak_allocated_GiB']:.3f}** 變為 **{shared['peak_allocated_GiB']:.3f} GiB**。Up/Down LoRA scope 的完整 training step 為 **{shared_train['total_gpu_ms']:.3f} ms**，相對 matched BF16 為 **{shared_train['total_gpu_ms']/matched_train['total_gpu_ms']:.3f}×**，training peak 為 **{shared_train['peak_allocated_GiB']:.3f} GiB**。\n")
    add(f"相對同範圍 E4M3FN，共享 exponent recovery step 為 **{shared_train['total_gpu_ms']/fp8_train['total_gpu_ms']:.3f}×**，峰值增加 **{shared_train['peak_allocated_GiB']-fp8_train['peak_allocated_GiB']:.3f} GiB**。差異主要出現在 training forward，兩者分別為 **{shared_train['forward_ms']:.3f}** 與 **{fp8_train['forward_ms']:.3f} ms**；backward 分別為 **{shared_train['backward_ms']:.3f}** 與 **{fp8_train['backward_ms']:.3f} ms**。\n")
    add('## 環境與比較組\n')
    add(table(['項目','設定'], [
        ['量測起始 Asia/Taipei',env['timestamp']], ['GPU',env['gpu']], ['CUDA_VISIBLE_DEVICES',env['cuda_visible_devices']],
        ['Torch / CUDA',f"{env['torch']} / {env['cuda']}"], ['Transformers / Triton',f"{env['transformers']} / {env['triton']}"],
        ['模型',env['model']], ['架構','32 layers，D=4096，F=14336，32 Q heads／8 KV heads，vocab=128256'],
        ['計算','BF16；SDPA；FP32 reference 停用 TF32'], ['LoRA','rank 32、alpha 64，Q/K/V/O/Up/Down'],
        ['Inference shapes','1×128、1×512、4×128、1×2048；use_cache=False，所有位置 logits'],
        ['Decode','context 128／512，32 tokens，略過前 4，重複 2 輪，共 56 samples'],
        ['Timing','forward 3 warmups＋12 samples；training 2 warmups＋5 samples'],
        ['Training','單一 microbatch，無 gradient accumulation／gradient checkpointing，eval-mode deterministic forward'],
        ['AdamW','lr 2e-5，weight decay 0，BF16 parameters／states，無 FP32 master copy'],
        ['Memory','GiB=2^30 bytes，PyTorch allocated／peak allocated；reserved 另存'],
        ['執行隔離','每組獨立程序依序使用實體 GPU1；GPU2 同時有 reasoning 任務，未鎖 GPU clocks']]))
    add('\n'+table(['variant','對應'], [
        ['bf16_plain','原始 BF16，無 adapters'], ['bf16_lora','標準 ver9 fit-only 的 repo LoRA 算法'],
        ['bf16_matched_adapter','BF16 Gate/Up/Down，Up/Down 使用與量化組一致的 B(Ax)'],
        ['mlp_fp8_all','Gate/Up/Down E4M3FN，兩個 FP8 bytes／int16 word'],
        ['v9_quantized','Gate/Up/Down shared E4＋兩組 sign/magnitude5／int16 word']]))
    add('\nRepo LoRA 的 Up/Down 原本每次 forward 會建立 `B @ A` dense ΔW，再做 `linear(x, ΔW)`。PackedLoRA 使用 `B(Ax)`。Matched BF16 組隔離這項 adapter 實作差異，Attention 的 repo LoRA 在各含 adapter 組中保持相同。Gate 量化組皆為 frozen backbone，recovery scope 只更新 Up/Down adapters。\n')
    add('## 整體 inference latency 與 memory\n')
    add('正式時間量測未安裝 FLOPs counter 或逐模組 hooks。GPU event intervals 包含實際 stream 等待 CPU enqueue 的間隙，wall time 則包含同步的端到端呼叫時間。\n')
    add(table(['設定','B','S','GPU median ms','p95 ms','wall ms','tokens/s','storage GiB','peak GiB','額外 peak GiB'], [
        [LABELS[r['variant']],r['batch'],r['sequence'],f"{r['gpu_median_ms']:.3f}",f"{r['gpu_p95_ms']:.3f}",f"{r['wall_median_ms']:.3f}",f"{r['tokens_per_second']:.1f}",f"{r['model_storage_GiB']:.3f}",f"{r['peak_allocated_GiB']:.3f}",f"{r['incremental_peak_GiB']:.3f}"] for r in inf]))
    add('\n![Inference comparison](inference_comparison.png)\n')
    add('### KV-cache decode\n')
    add('每輪先做 prefill，之後每次 forward 產生一個 token，KV 長度隨步數增長。Peak 包含 model、cache 與 decode 暫存。\n')
    add(table(['設定','初始 context','median ms/token','p95 ms/token','tokens/s','peak GiB'], [
        [LABELS[r['variant']],r['context'],f"{r['median_ms_per_token']:.3f}",f"{r['p95_ms_per_token']:.3f}",f"{r['tokens_per_second']:.2f}",f"{r['peak_allocated_GiB']:.3f}"] for r in dec]))
    add('\n## Training overhead\n')
    add('`lora_all` 對應初始 fit，更新 Q/K/V/O/Up/Down LoRA。`recovery` 僅更新 Up/Down LoRA，是量化 runtime 的比較 scope，標準 ver9 runner 不會自動執行此階段。`full_backward` 為原始模型全參數反傳，`full_adamw` 再加完整 AdamW step。不同 scope 的 trainable parameter 數量與 optimizer 成本需分開解讀。\n')
    add(table(['設定','scope','B','S','forward ms','backward ms','AdamW ms','總 GPU ms','wall ms','peak GiB','state GiB'], [
        [LABELS[r['variant']],r['scope'],r['batch'],r['sequence'],f"{r['forward_ms']:.3f}",f"{r['backward_ms']:.3f}",f"{r['optimizer_ms']:.3f}",f"{r['total_gpu_ms']:.3f}",f"{r['wall_ms']:.3f}",f"{r['peak_allocated_GiB']:.3f}",f"{r['optimizer_state_GiB']:.3f}"] for r in train]))
    add('\n![Training comparison](training_comparison.png)\n')
    add('### Saved tensors、gradients 與 optimizer\n')
    saved = []
    for r in flops:
        if r['scope']=='inference': continue
        t = next(x for x in train if x['variant']==r['variant'] and x['scope']==r['scope'] and x['batch']==1 and x['sequence']==128)
        saved.append([LABELS[r['variant']],r['scope'],f"{t['trainable_values']:,}",f"{t['gradient_GiB']:.3f}",f"{r['unique_saved_nonpersistent_bytes']/GiB:.3f}"])
    add(table(['設定','scope','trainable values','gradient GiB','saved 非持久 storage GiB'],saved))
    add('\nSaved storage 是整個 forward 保存過的非持久 tensors 去重總量，包含 activations、dense ΔW 和解碼權重，並非 live-range peak，不能與其他欄相加當成峰值。量化 recovery 用 differentiable reference，將 BF16-rounded operands 提升為 FP32 做兩路乘加；輸入梯度所需的浮點權重及暫存會改變 peak。\n')
    add('## FLOPs 與 tile overhead\n')
    add('每個 multiply-add 計 2 FLOPs。Dispatch 計數包括 GEMM／BMM／SDPA，補上 GQA head 維度，並加回自訂 Triton kernel 的 logical matmul。SDPA 採 dense-equivalent S×S 計數，實際 causal kernel 可略過上三角。位元操作、所有轉型、逐元素與解碼 exp2 沒有全部換算成此 FLOPs 欄，不能將其解讀為硬體指令總量。\n')
    add(table(['設定','scope','S','forward T FLOPs','backward T FLOPs','合計 T FLOPs'], [
        [LABELS[r['variant']],r['scope'],r['sequence'],f"{r['forward_flops']/1e12:.6f}",f"{r['backward_flops']/1e12:.6f}",f"{r['forward_backward_flops']/1e12:.6f}"] for r in flops]))
    add('\n對 T=B×S，dense projection 為 $2TN_{in}N_{out}$ FLOPs，三個 MLP backbone 合計 $6TDF$。兩個量化組保留完整 shapes，因此 logical matmul FLOPs 相同。低秩 update 為 $2Tr(N_{in}+N_{out})$，repo materialized update 為 $2rN_{in}N_{out}+2TN_{in}N_{out}$，另有 scale 和加總。RMSNorm 的估計為每 row $4D+2$ 次操作，另存於模組資料；dispatch matmul 為零仍有 reduction／rsqrt／乘法成本。\n')
    add('### Packed tile 與 decode\n')
    add('兩種 kernel 皆使用 BM=16、BN=32、BK=32。Prefill 的 M 是 16 的整數倍，單 token decode 仍執行 M=16 的 tile，因此 packed projection 的 padded matmul 量為 logical 的 16 倍。此倍率只適用 packed projections。每個 M tile 重新處理對應權重的解碼與 scale，實際 DRAM traffic 還受 cache 影響。\n')
    add(table(['設定','工作負載','logical G FLOPs','packed logical G FLOPs','packed padded G FLOPs','解碼 lanes ×10⁹'], [
        [LABELS[r['variant']],r['mode'],f"{r['logical_forward_flops']/1e9:.3f}",f"{r['packed_logical_flops']/1e9:.3f}",f"{r['packed_padded_matmul_flops']/1e9:.3f}",f"{r['decoded_weight_lane_evaluations']/1e9:.3f}"] for r in workloads if r['batch']==1 and r['sequence'] in (1,128) and r['mode'] in ('prefill','decode_after_128')]))
    add('\n## Attention／MLP／Norm 與其他分組\n')
    add('以下為 B=1、S=128。分組只加總互不包含的頂層 modules。`isolated sum` 為獨立呼叫各模組 median 的總和，`kernel busy` 是實際 CUDA kernel durations 的加總，兩者與端到端 latency 有不同計量範圍。額外 peak 欄為該 group 最大單模組 isolated peak，無法直接相加為整體 peak。RoPE 的個別 isolated 呼叫未另外捕捉，提供 trace kernel 與 storage 數據。\n')
    add(table(['設定','group','數量','storage GiB','forward T FLOPs','isolated sum ms','kernel busy ms','最大額外 peak MiB'], [
        [LABELS[r['variant']],r['group'],r['module_count'],f"{r['storage_GiB']:.5f}",f"{r['forward_matmul_attention_flops']/1e12:.6f}",f"{r['isolated_forward_sum_ms']:.3f}" if r['isolated_forward_sum_ms']!='' else '—',f"{r['forward_kernel_busy_ms']:.3f}" if r['forward_kernel_busy_ms']!='' else '—',f"{r['isolated_incremental_peak_max_bytes']/2**20:.3f}" if r['isolated_incremental_peak_max_bytes']!='' else '—'] for r in groups if r['scope']=='inference' and r['sequence']==128]))
    add('\n### Recovery 的模組級 forward／backward\n')
    add(table(['設定','group','forward T FLOPs','backward T FLOPs','forward kernel ms','backward kernel ms'], [
        [LABELS[r['variant']],r['group'],f"{r['forward_matmul_attention_flops']/1e12:.6f}",f"{r['backward_matmul_attention_flops']/1e12:.6f}",f"{r['forward_kernel_busy_ms']:.3f}" if r['forward_kernel_busy_ms']!='' else '—',f"{r['backward_kernel_busy_ms']:.3f}" if r['backward_kernel_busy_ms']!='' else '—'] for r in groups if r['scope']=='recovery' and r['sequence']==128]))
    add('\n### 第一個 block 細部例子\n')
    wanted = ['input_layernorm','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
              'post_attention_layernorm','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
    selected = [r for r in modules if r['scope']=='inference' and r['sequence']==128 and
                r['variant'] in ('bf16_matched_adapter','mlp_fp8_all','v9_quantized') and
                r['name'].removeprefix('model.layers.0.') in wanted and r['name'].startswith('model.layers.0.')]
    add(table(['設定','模組','storage MiB','G FLOPs','isolated ms','額外 peak MiB'], [
        [LABELS[r['variant']],r['name'].removeprefix('model.layers.0.'),f"{int(r['static_storage_bytes'])/2**20:.3f}",f"{int(r['corrected_forward_matmul_attention_flops'])/1e9:.4f}",f"{float(r['isolated_forward_median_ms']):.4f}",f"{int(r['isolated_incremental_peak_bytes'])/2**20:.3f}"] for r in selected]))
    add('\n全部 32 層與子模組見 `module_metrics.csv`。父子 inclusive storage／FLOPs／time 不能全部相加。Repo LoRA 的 A/B `.weight` 直接參與 B@A，A/B 子模組本身沒有 forward event，相關計算歸屬 wrapper。\n')
    add('### Kernel 呼叫數與工作量\n')
    kernel_counts = []
    for variant in VARIANTS:
        for scope in ('inference', 'recovery'):
            path = HERE/f'{variant}_s128_{scope}_kernels.csv'
            if not path.exists():
                continue
            events = read_csv(path)
            kernel_counts.append([LABELS[variant], scope, sum(int(r['count']) for r in events),
                                  f"{sum(float(r['total_us']) for r in events)/1000:.3f}", len(events)])
    add(table(['設定', 'scope', 'kernel count', 'kernel busy ms', 'kernel names'], kernel_counts))
    add('\n兩個量化組的 inference kernel 數量相同。Reference recovery 的 word 解碼與暫存處理由 PyTorch operations 執行，共享 exponent 的 kernel 呼叫數較多。逐次 launch 的直接 owner 與每個 module 的 forward／backward 歸屬均已保存，可對照額外 training forward 時間。\n')
    add('## 一次性量化與三路校準成本\n')
    prep = json.loads((HERE/'preparation.json').read_text())
    add('兩種格式皆以相同 Gate／Up／Down 5×5×5 clipping 搜尋、相同 synthetic hidden inputs 測試，direct runtime 調用不包含 Attention pruning。記錄的 reconstruction error 是本次 synthetic FFN calibration 數值，不代表任務準確率。\n')
    add(table(['格式','tokens','125 candidates 秒數','額外 peak GiB','最佳 Gate/Up/Down clip','NMSE'], [
        [r['variant'],r['tokens'],f"{r['seconds']:.4f}",f"{r['incremental_peak_bytes']/GiB:.4f}",str([r['details'][0][k] for k in ('gate_clip','up_clip','down_clip')]),f"{r['details'][0]['reconstruction_error']:.7g}"] for r in prep]))
    setup = []
    for variant, result in data.items():
        setup.append([LABELS[variant],'load + transfer',f"{result['info']['load_seconds']:.4f}"])
        for row in result['info']['setup']:
            setup.append([LABELS[variant],row['operation'],f"{row['seconds']:.4f}"])
    add('\n'+table(['設定','操作','秒數'],setup))
    comparison = {r['variant']:r for r in prep if r['tokens']==2048}
    shared_error = comparison['shared_all_three']['details'][0]['reconstruction_error']
    fp8_error = comparison['fp8_all_three']['details'][0]['reconstruction_error']
    add(f'\n在同一個 block 的 2048 synthetic tokens 上，最佳 shared-exponent NMSE 為 {shared_error:.7g}，E4M3FN 為 {fp8_error:.7g}，相對降低 {(1-shared_error/fp8_error)*100:.2f}%。此結論限於該 FFN calibration sample，沒有推論 task accuracy。\n')
    add('\nConversion timing 為全模型逐層 quantize／pack。校準 timing 是一個真實尺寸 MLP block，逐 block 釋放候選與快取。線性乘 32 只能作外推，完整 runtime 還需 guide 收集、CPU/GPU 搬移、search／official 評估與 recovery。以下為 32 blocks 的純校準時間外推。\n')
    add(table(['格式','tokens','32 blocks 外推秒數'], [[r['variant'],r['tokens'],f"{r['seconds']*32:.2f}"] for r in prep]))
    add('\n## 計量定義、限制與驗證\n')
    add('主要 latency 使用無 instrumentation 的 run。逐模組 hook intervals 在 FLOPs tracing 下含有額外 CPU enqueue 間隙，保留於 raw modules CSV 供階層追蹤；報告採用 isolated calls 和 trace kernel busy。Backward kernel 透過 autograd sequence number 回查 forward owner，再由 CUDA runtime／driver launch correlation 歸屬，排除同名 GPU annotation 的重複計數。未歸屬部分保留在 attribution 與 `trace_validation.json`。\n')
    add('Module allocator delta／net bytes 允許為負值，表示 region 釋放先前分配。Isolated peak 以 reset_peak_memory_stats 測量，baseline 包含已存在的模型與 captured inputs，僅報額外 allocated memory。Reserved memory 含 caching allocator 保留，未當成 active peak。GPU 數據不包含 driver、其他程序及 CPU shadows。\n')
    add('各組 quantized overhead 的 clipping 固定 1，LoRA 正常初始化並經短暫 warmup updates；沒有套用既有 task-trained adapters。兩種三矩陣量化格式的靜態 bytes 與 logical FLOPs 相同，差異集中於編碼、解碼、量化誤差與執行路徑。實測性能和精度結論限於本架構、dtype、backend、GPU、shapes 與 scope，無 task accuracy 或全任務訓練總時數結論。\n')
    add('完整 BF16 AdamW 的 state 沿用 BF16 參數精度，未包含 FP32 master weights。Host peak RSS 包含模型載入、量化與 profiler，不等於穩態 host training memory。GPU2 任務與系統排程可能影響 tail latency，故保留所有 raw samples、p95 與 stdev。\n')
    add(table(['設定','host peak RSS GiB'], [[LABELS[v],f"{data[v]['host_peak_rss_bytes']/GiB:.3f}"] for v in VARIANTS]))
    add('\n驗證涵蓋五組設定、四種 prefill shapes、兩種 decode context、三種 training shapes、17 份 forward／training 模組 profiles 與 9 份 kernel traces。檢查 timing sample 數量、finite loss、分組 FLOPs 守恆、兩種量化格式的 storage／logical FLOPs 一致，以及量測來源 hash。\n')
    add('## 資料與重現\n')
    add(table(['檔案','內容'], [
        ['[environment.json](environment.json)','GPU1、軟體、架構、seed、fit-only／quantized 對應'],
        ['[inference_summary.csv](inference_summary.csv)','forward latency、throughput、storage、allocated／reserved memory'],
        ['[training_summary.csv](training_summary.csv)','forward／backward／AdamW latency、gradient／state、training peak'],
        ['[decode_summary.csv](decode_summary.csv)','KV-cache per-token latency 與 memory'],
        ['[module_metrics.csv](module_metrics.csv)','所有 Transformer modules 的 FLOPs、memory、forward／backward kernel time'],
        ['[group_metrics.csv](group_metrics.csv)','Attention、MLP、Norm、Embedding、LM head、RoPE 分組'],
        ['[flops_summary.csv](flops_summary.csv)、[analytical_workloads.csv](analytical_workloads.csv)','logical FLOPs、tile padding、decode 工作量'],
        ['[preparation.json](preparation.json)','兩種格式的 125 組三路校準時間、peak、NMSE'],
        ['`*_summary.json`、`*_flops.json`','raw samples、operator FLOPs 與 saved tensors'],
        ['`*_isolated.csv`、`*_operators.csv`、`*_kernels.csv`','逐模組獨立呼叫、operator 與真正 CUDA kernels'],
        ['`*_trace.json.gz`、`*_kernel_launch_attribution.csv`','原始時間線與 launch／module 歸屬'],
        ['[validation.json](validation.json)、[trace_validation.json](trace_validation.json)','覆蓋、FLOPs、kernel 時間守恆與來源核對'],
        ['[measurement_source_sha256.json](measurement_source_sha256.json)、`source_snapshot/`','實測時來源 hash 與完整來源快照'],
        ['[benchmark.py](benchmark.py)、[make_report.py](make_report.py)、[process_traces.py](process_traces.py)','重現與報告產生程式']]))
    add('\n量測 helper 沿用 `logs/stripv8/overhead/benchmark.py`，來源 hash 與 snapshot 已保存。以下命令會重寫 ver9 overhead 同名數據。\n')
    add('```bash\ncd /workspace/P78123011/MediaTek_2026_LoRA\nCUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \\\n/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv9/overhead/benchmark.py\nMPLCONFIGDIR=/tmp/stripv9-overhead-mpl /dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv9/overhead/make_report.py\n```\n')
    (HERE/'overhead_report.md').write_text('\n\n'.join(sections), encoding='utf-8')


def main():
    from process_traces import main as process_traces
    process_traces()
    data = {variant: json.loads((HERE/f'{variant}_summary.json').read_text()) for variant in VARIANTS}
    c = gather(data)
    workloads = analytical(data, c['module_metrics'])
    validate(data, c)
    plots(c)
    report(data, c, workloads)
    assert (HERE/'overhead_report.md').read_text().count('```')%2==0
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
              (HERE/'benchmark.py', HERE/'make_report.py', HERE/'process_traces.py')}
    (HERE/'report_source_sha256.json').write_text(json.dumps(hashes, indent=2))
    (HERE/'complete.json').write_text(json.dumps(dict(success=True, report='overhead_report.md', validation='validation.json'), indent=2))
    print('PASS ver9 overhead coverage, FLOPs/storage checks, source hashes, kernel attribution and report')


if __name__=='__main__':
    main()
