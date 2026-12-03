"""Consolidate v10 INT8+ overhead measurements and actual pre-compression training."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VARIANTS = ['bf16_plain', 'bf16_lora', 'mlp_int8_only', 'v10_int8plus']
LABELS = {'bf16_plain': '原始 BF16（無 adapter）', 'bf16_lora': 'BF16 LoRA r16（v10 訓練階段）',
          'mlp_int8_only': '僅 MLP INT8（folded）', 'v10_int8plus': 'v10 INT8+（folded）'}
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


def validate(data, c):
    for variant in VARIANTS:
        assert len(data[variant]['inference']) == 4
        assert len(data[variant]['decode']) == 2
    baseline = next(r for r in c['flops_summary'] if r['variant']=='bf16_plain' and r['scope']=='inference' and r['sequence']==128)
    for variant in ('mlp_int8_only', 'v10_int8plus'):
        row = next(r for r in c['flops_summary'] if r['variant']==variant and r['scope']=='inference' and r['sequence']==128)
        assert row['forward_flops'] == baseline['forward_flops'], (variant, row, baseline)
        assert not data[variant]['training']
    assert all(json.loads((HERE/f'{v}_s128_inference_flops.json').read_text())['triton_matmul_flops_added']==0 for v in VARIANTS)
    for variant in VARIANTS:
        root = next(r for r in c['module_metrics'] if r['variant']==variant and r['scope']=='inference' and r['sequence']==128 and r['name']=='<root>')
        boundaries = [r for r in c['group_metrics'] if r['variant']==variant and r['scope']=='inference' and r['sequence']==128]
        assert sum(int(float(r['storage_GiB'])*GiB) for r in boundaries) == int(root['static_storage_bytes'])
    (HERE/'coverage_validation.json').write_text(json.dumps(dict(success=True, forward_dense_flops_match=True,
        large_token_packed_gemms_counted_once=True, module_storage_groups_reconcile=True,
        quantized_recovery_not_applicable=True), indent=2))


def relative(c):
    rows = []
    for row in c['inference_summary']:
        base = next(r for r in c['inference_summary'] if r['variant']=='bf16_plain' and
                    r['batch']==row['batch'] and r['sequence']==row['sequence'])
        rows.append(dict(variant=row['variant'], batch=row['batch'], sequence=row['sequence'],
            gpu_latency_ratio=row['gpu_median_ms']/base['gpu_median_ms'],
            wall_latency_ratio=row['wall_median_ms']/base['wall_median_ms'],
            weight_reduction_percent=100*(1-row['model_storage_GiB']/base['model_storage_GiB']),
            peak_reduction_percent=100*(1-row['peak_allocated_GiB']/base['peak_allocated_GiB'])))
    write_csv('relative_overhead.csv', rows)
    return rows


def analytical(c):
    # FLOP convention: multiply+add=2. Query heads=32, head dim=128,
    # so QK + PV are 4*4096*B*Q*KV per layer (full square convention).
    D, F, KV, L, V, R = 4096, 14336, 1024, 32, 128256, 16
    projection_values = L*(2*D*D+2*D*KV+3*D*F)+V*D
    lora_values = L*(2*D*D+2*D*KV+2*D*F)
    constant = 2*R*lora_values  # repo creates B@A once per projection per forward
    rows=[]
    for variant in VARIANTS:
        for b, q, kv, mode in ((1,128,128,'prefill'), (1,512,512,'prefill'), (4,128,128,'prefill'),
                               (1,2048,2048,'prefill'), (1,1,129,'decode_after_128'), (1,1,513,'decode_after_512')):
            dense = 2*b*q*projection_values + 4*L*D*b*q*kv + 128*b*q  # shared RoPE frequency bmm
            adapter = (constant + 2*b*q*lora_values) if variant=='bf16_lora' else 0
            rows.append(dict(variant=variant,batch=b,query=q,kv_length=kv,mode=mode,
                             dense_matmul_attention_flops=dense,adapter_extra_flops=adapter,
                             logical_forward_flops=dense+adapter,
                             attention_flops=4*L*D*b*q*kv,
                             calibration_candidate_search_included=False))
    write_csv('analytical_workloads.csv',rows)
    # Ensure the analytical model agrees with dispatcher profiles at both lengths.
    for row in c['flops_summary']:
        if row['scope']=='inference':
            expected=next(r for r in rows if r['variant']==row['variant'] and r['batch']==1 and r['query']==row['sequence'])
            assert row['forward_flops']==expected['logical_forward_flops'], (row, expected)
    return rows


def plots(c):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/stripv10-overhead-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['BF16','BF16 LoRA r16','MLP INT8','v10 INT8+']
    colors=['#7b8794','#5c6bc0','#da9947','#288c9b']
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,seq in zip(axes[:2],(128,512)):
        selected=[next(r for r in c['inference_summary'] if r['variant']==v and r['batch']==1 and r['sequence']==seq) for v in VARIANTS]
        ax.bar(names,[r['gpu_median_ms'] for r in selected],color=colors)
        ax.set_title(f'Prefill B=1 S={seq}');ax.set_ylabel('Forward GPU ms');ax.tick_params(axis='x',rotation=15)
    selected=[next(r for r in c['inference_summary'] if r['variant']==v and r['batch']==1 and r['sequence']==512) for v in VARIANTS]
    axes[2].bar(names,[r['peak_allocated_GiB'] for r in selected],color=colors)
    axes[2].set_title('Peak allocated B=1 S=512');axes[2].set_ylabel('GiB');axes[2].tick_params(axis='x',rotation=15)
    fig.tight_layout();fig.savefig(HERE/'inference_comparison.png',dpi=160);plt.close(fig)
    selected=[next(r for r in c['training_summary'] if r['variant']==v and r['scope']==scope and r['batch']==1 and r['sequence']==128)
              for v,scope in (('bf16_plain','full_backward'),('bf16_plain','full_adamw'),('bf16_lora','lora_all'))]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    names_train=['BF16 backward','BF16 AdamW','v10 BF16 LoRA fit']
    bottom=[0.,0.,0.]
    for key,label,color in (('forward_ms','Loss forward','#7b8794'),('backward_ms','Backward','#5c6bc0'),('optimizer_ms','Optimizer','#da9947')):
        values=[r[key] for r in selected]
        axes[0].bar(names_train,values,bottom=bottom,label=label,color=color)
        bottom=[a+b for a,b in zip(bottom,values)]
    axes[0].set_ylabel('Median phase time (ms), B=1 S=128');axes[0].legend()
    axes[1].bar(names_train,[r['peak_allocated_GiB'] for r in selected],color=['#7b8794','#5c6bc0','#288c9b'])
    axes[1].set_ylabel('Peak allocated GiB');fig.tight_layout();fig.savefig(HERE/'training_comparison.png',dpi=160);plt.close(fig)


def report(data,c,ratios,workloads):
    env=json.loads((HERE/'environment.json').read_text())
    prep=json.loads((HERE/'preparation.json').read_text())
    rows=[]
    for variant in VARIANTS:
        p=next(r for r in c['inference_summary'] if r['variant']==variant and r['batch']==1 and r['sequence']==512)
        d=next(r for r in c['decode_summary'] if r['variant']==variant and r['context']==512)
        ratio=next(r for r in ratios if r['variant']==variant and r['batch']==1 and r['sequence']==512)
        rows.append([LABELS[variant],f"{p['model_storage_GiB']:.3f}",f"{p['peak_allocated_GiB']:.3f}",
                     f"{p['gpu_median_ms']:.3f}",f"{ratio['gpu_latency_ratio']:.3f}×",f"{d['median_ms_per_token']:.3f}"])
    vr=next(r for r in ratios if r['variant']=='v10_int8plus' and r['batch']==1 and r['sequence']==512)
    bd=next(r for r in c['decode_summary'] if r['variant']=='bf16_plain' and r['context']==512)
    vd=next(r for r in c['decode_summary'] if r['variant']=='v10_int8plus' and r['context']==512)
    finding=(f"相較原始 BF16，v10 的模型儲存減少 **{vr['weight_reduction_percent']:.1f}%**，"
             f"S=512 prefill latency 增加 **{100*(vr['gpu_latency_ratio']-1):.1f}%**，"
             f"context=512 decode latency 增加 **{100*(vd['median_ms_per_token']/bd['median_ms_per_token']-1):.1f}%**。"
             '本次量測顯示目前實作能省儲存空間，但沒有達成「相對原始 BF16 不增加 latency」。'
             '完整矩陣維度與 logical dense FLOPs 保持相同；INT8 儲存不等同使用原生 INT8 GEMM，'
             '此路徑仍以 BF16 dot 計算，並增加解包、scaling 與暫存處理。')
    sections=['# STRIPv10 inference、training 與離線壓縮 overhead 報告',
        f"量測時間：`{env['timestamp']}`；GPU1 `{env['gpu']}`。完整原始檔與重現程式均在本目錄。",
        '## 主要結果（B=1，S=512）',
        table(['方法','模型儲存 GiB','推論 peak GiB','prefill GPU ms','對 BF16 latency ratio','decode ms/token'],rows),
        finding,
        '以上數值來自此輪獨立量測；此處不沿用 GEPQ 文件中的準確率、容量或速度。'
        ' ver10 能否加速必須分開看 prefill 與 decode，不能由權重縮小推導 latency 一定下降。',
        '## 比較範圍與實際方法',
        '模型為 Meta-Llama-3-8B causal LM，32 層、hidden 4096、FFN 14336、Q heads 32、KV heads 8、vocab 128256。'
        '模型和 logits head 均保持完整維度。所有方法使用 BF16 activations、SDPA、eager execution，無 torch.compile 或 CUDA Graphs。'
        'LoRA 為 Q/K/V/O/Up/Down，rank 16、alpha 64，與 GPU2 本次 NLG 啟動設定一致。',
        table(['variant','內容'],[
            ['bf16_plain','原始 BF16，無 adapter 推論；另量 full backward 和 full AdamW 參考。'],
            ['bf16_lora','repo 普通 BF16 LoRA；是 ver10 壓縮前真正的 fit 路徑。'],
            ['mlp_int8_only','Up/Down 合併 LoRA，再與 Gate 一同用校準 clips 存 INT8；Attention 合併後維持 BF16，embedding/head/norm BF16。'],
            ['v10_int8plus','GEPQ M2–M8 無剪枝版本：folded Gate/Up/Down、Q/K/V/O 與 token embedding INT8，head/norm BF16。']]),
        '這是 overhead 實驗：載入原始 pretrained 權重、fresh zero-B LoRA，以固定 seed 25252 產生 token IDs。'
        '不是 GPU2 尚未完成的 NLG 訓練 checkpoint，也不量測準確率。zero-B 不會移除 repo adapter 的運算；'
        'folding 後的有效 dense 權重與原始 BF16 相同，因此 BF16 是對應的無 adapter 計算基準。',
        'MLP-only 與 ver10 使用相同 M6/M7 FFN clipping manifest，隔離 Attention/embedding INT8 的額外影響。'
        'MLP-only 是純量化對照，沒有 recovery 或額外 LoRA branches。這次 INT8 是 signed integer，並非 ver8 的 FP8 或 ver9 的 shared exponent。',
        '## 重複次數、shape 與 timing',
        'Prefill shapes：(1,128)、(1,512)、(4,128)、(1,2048)。每組 3 warmups + 12 measurements，保存全部 samples、median、p95、stdev。'
        'CUDA events 的 elapsed time 是 GPU stream 區間（可能含 host enqueue gaps）；wall time 另外保存。吞吐以 wall median 計算。',
        'Decode：context 128/512，各 2 次、每次生成 32 tokens，捨棄前 4 tokens，使用真實 KV cache；只量每次單 token forward，'
        '不含 prefill、sampling 與完整 tokenizer/generate pipeline。表中 p95 由原始 sample 分布計算。',
        table(['方法','batch','seq','GPU median ms','GPU p95 ms','wall median ms','tokens/s','peak GiB'],[
            [LABELS[r['variant']],r['batch'],r['sequence'],f"{r['gpu_median_ms']:.3f}",f"{r['gpu_p95_ms']:.3f}",
             f"{r['wall_median_ms']:.3f}",f"{r['tokens_per_second']:.1f}",f"{r['peak_allocated_GiB']:.3f}"] for r in c['inference_summary']]),
        '![Inference latency and memory](inference_comparison.png)',
        '## 訓練成本：只量真正會執行的階段',
        'ver10 的訓練是量化前 BF16 LoRA；量化後權重是 frozen integer buffers，正式流程沒有 backward、optimizer 或 recovery。'
        '因此不對 v10 deployed INT8 模型虛構可訓練參數或硬跑 recovery。MLP-only 同樣視為部署格式，training 欄不適用。',
        '以下量測 7 steps，捨棄前 2 steps；分開記錄 loss forward、backward、optimizer CUDA events 與完整 wall time。'
        '無 gradient checkpointing；full_backward 不配置 optimizer，full_adamw 與 lora_all 使用 AdamW、lr 2e-5。'
        '這是單個 microbatch 的成本，並非 NLG 的 gradient accumulation=8、資料載入、週期評估與 2000-step 完整總耗時。',
        table(['方法／scope','batch','seq','trainable M','forward ms','backward ms','optimizer ms','wall ms','peak GiB','optimizer GiB'],[
            [LABELS[r['variant']]+' / '+r['scope'],r['batch'],r['sequence'],f"{r['trainable_values']/1e6:.2f}",
             f"{r['forward_ms']:.3f}",f"{r['backward_ms']:.3f}",f"{r['optimizer_ms']:.3f}",f"{r['wall_ms']:.3f}",
             f"{r['peak_allocated_GiB']:.3f}",f"{r['optimizer_state_GiB']:.3f}"] for r in c['training_summary']]),
        '![Training latency and memory](training_comparison.png)',
        '這裡測得的是 repo 目前的 LoRA forward/backward，包含其 B@A materialization，不能視為所有標準低秩 LoRA 實作的共同成本。',
        '## 離線壓縮：實際跑全部 32 層',
        f"guide 為 16×128 synthetic tokens，最多 2048 tokens/層；先記錄原始 BF16 LoRA FFN outputs。"
        f"實測 capture + FFN calibration + Attention + embedding 合計 **{prep['total_compression_seconds']:.3f} 秒**（不含模型載入）。",
        'Up/Down 先在 FP32 合併 W0+sBA，以 5×5 組 clip 最小化完整 FFN-output NMSE；固定兩者後用 5 個候選選 Gate。'
        'Grid={1,.995,.99,.98,.95}，誤差相同時取較大 clip。這是 coordinate search，不是 5³ 的同時聯合搜尋。'
        'Attention 依來源先將合併權重 round 到 BF16，再按 weight MSE 選 INT8 clip；embedding clip=1。所有步驟 no_grad。',
        table(['操作','seconds','baseline GiB','peak GiB','incremental GiB'],[
            [r['operation'],f"{r['seconds']:.3f}",f"{r['baseline_allocated_bytes']/GiB:.3f}",
             f"{r['peak_allocated_bytes']/GiB:.3f}",f"{r['incremental_peak_bytes']/GiB:.3f}"] for r in prep['stages']]),
        '逐層 FFN 搜尋時間、peak memory、候選勝出 clips 與 NMSE 都在 [preparation.json](preparation.json)。'
        'peak 是當下模型已逐步替換後的 allocated memory，不是每層彼此可直接相加的獨立額外記憶體。'
        '正式 NLG guide 的長度分布不同，這個壓縮時間不能直接當成真實 NLG 任務的校準耗時。',
        '## Transformer 內部模組與 Attention／MLP／Norm 聚合',
        '每個 named module 保存 static storage、input/output bytes、saved tensor references、forward/backward FLOPs、'
        'CUDA-event inclusive/exclusive latency。另對捕捉的實際 inputs 作 2 warmups + 6 isolated forwards，記錄每個 module 的獨立 latency 與 incremental peak。'
        '這些模組重播與 profiler 不納入上面的無 hook end-to-end latency。',
        '下表為 S=128 inference 的邊界模組聚合；Attention 每層 self_attn，MLP 每層 mlp，Norm 為 65 個 RMSNorm。'
        '不將容器和子模組重複累加。kernel busy time 由實際 CUDA launch correlation 歸屬，與 isolated latency sum 及 end-to-end latency 有不同意義。',
        table(['方法','group','count','storage GiB','GEMM+Attention GFLOPs','kernel busy ms','isolated sum ms'],[
            [LABELS[r['variant']],r['group'],r['module_count'],f"{r['storage_GiB']:.4f}",
             f"{r['forward_matmul_attention_flops']/1e9:.3f}",
             f"{r['forward_kernel_busy_ms']:.3f}" if r['forward_kernel_busy_ms']!='' else 'N/A',
             f"{r['isolated_forward_sum_ms']:.3f}" if r['isolated_forward_sum_ms']!='' else 'N/A']
            for r in c['group_metrics'] if r['scope']=='inference' and r['sequence']==128]),
        '完整 q/k/v/o、gate/up/down、layer、norm、embedding、LM head 資料見 [module_metrics.csv](module_metrics.csv)。'
        '訓練 S=128 的 module forward/backward FLOPs、backward event 時間、saved activations 也在此表；'
        '真實 backward kernel 歸屬另見 bf16_plain_s128_full_backward_module_kernel_attribution.csv、'
        'bf16_lora_s128_lora_all_module_kernel_attribution.csv。',
        '## FLOPs 定義與驗證',
        '一次 multiply+add=2 FLOPs。PyTorch FlopCounterMode 計 GEMM，GQA SDPA 自訂 QK/PV 與 backward recomputation 公式。'
        'FLOPs 表以矩陣乘法與 Attention 計算為主，整數取位、memory loads、scale、SiLU/Norm、softmax、loss 與 AdamW 不混成同一個完整 FLOP 數。'
        'Norm/SiLU 另有近似 elementwise FLOPs 欄位，並非完整全部 elementwise 操作量。',
        'v10 在 M>16 時先解包成暫時 BF16 weight，再呼叫 F.linear；dispatch 已看得到 GEMM，不能像前版隱藏 Triton GEMM 再加一次。'
        '此次 large-token profiler 的補加 FLOPs 必須為 0，並驗證 MLP-only、v10 和 BF16 的 dense forward FLOPs 相等。'
        '小 token fused kernels 則用完整矩陣 logical FLOPs；實際 tile padding、split-K、重複載入與整數解碼不是 logical FLOPs。'
        'M≤16 時沿用 GEPQ fused 路徑，一次讀 INT16 解兩個 signed INT8，Up 使用兩個 accumulator，Down 使用 split-K=8；'
        'BF16 operands 做 dot、FP32 累加後再乘 row scale。這和 M>16 先把每個權重 dequantize 並 round 到 BF16 的算術有些微差異，不能宣稱跨兩種路徑 bit-identical。',
        table(['方法','seq','scope','forward TFLOPs','backward TFLOPs','saved nonpersistent GiB'],[
            [LABELS[r['variant']],r['sequence'],r['scope'],f"{r['forward_flops']/1e12:.6f}",
             f"{r['backward_flops']/1e12:.6f}",f"{r['unique_saved_nonpersistent_bytes']/GiB:.4f}"] for r in c['flops_summary']]),
        '分析式 `2*T*Σ(out*in)+4*layers*hidden*B*Q*KV+128*T` 用於無 adapter 的 dense 模型（最後一項為 shared RoPE frequency BMM）；'
        'repo LoRA 另加每次 forward 的 `2*r*Σadapter(out*in)` materialization 與對輸入的第二次完整矩陣乘法。'
        '兩種長度的分析值與 dispatcher profile 交叉驗證，prefill/decode 的數值在 [analytical_workloads.csv](analytical_workloads.csv)。',
        '## 記憶體與速度的解讀限制',
        '模型儲存量按 unique tensor storage 去重，包含 parameters/buffers、INT16 words、FP32 row scales；'
        '它是實際配置的 persistent storage bytes，並非單算參數個數。兩個 INT8 共用 INT16，scale 額外占空間。'
        'BF16 activations、完整 untied BF16 LM head、norm 與 KV cache 仍存在，因此整個 causal LM 不會剛好縮成一半。',
        'Allocated baseline、peak、incremental peak、reserved 分開記錄；PyTorch allocator 數值不等於 nvidia-smi 的程序總顯存。'
        '解包的暫時 BF16 dense weight會提高當前 projection 的 peak，但 forward 後不保留完整 BF16 cache。'
        'saved_tensor_reference_bytes 可以因相同 tensor 多次被引用而重複，unique_saved_nonpersistent_bytes 才是去重後保存的非持久 storage；後者也包含 autograd 暫存，不只是使用者可見 activation。',
        'CPU/GPU profiling 會擾動時間；hook 的 inclusive latency 不能直接當成純 kernel busy time，'
        '模組間 overlap、容器包含關係也使逐列相加不一定等於 end-to-end。'
        '其他 GPU 上另有實驗，雖然 GPU1 獨立，CPU、I/O、功耗與溫度仍可能影響結果；量測未鎖頻。'
        '每個 variant 使用新 process，GPU 計時先 warmup；offline packing 可含首次 kernel compilation/autotuning，推論表則不含首次 compilation。',
        '## 檔案索引與重現',
        table(['檔案','用途'],[
            ['environment.json、measurement_source_sha256.json、source_snapshot/','環境與量測啟動時的來源快照；報告程式在讀取數據後修訂，最終版本另記 report_source_sha256.json'],
            ['inference_summary.csv、decode_summary.csv、relative_overhead.csv','無 hook 推論、decode 與相對 overhead'],
            ['training_summary.csv、flops_summary.csv','訓練時間／記憶體／矩陣 FLOPs'],
            ['module_metrics.csv、group_metrics.csv','全部 named modules 與群組聚合'],
            ['preparation.json、validation.json、coverage_validation.json、trace_validation.json','實際校準與一致性檢查'],
            ['*_operators.csv、*_kernels.csv、*_trace.json.gz','原始算子／kernel／Chrome traces'],
            ['*_summary.json、*_modules.csv、*_isolated.csv、*_flops.json','逐 variant 原始 samples／模組資料'],
            ['benchmark.py、measurement_core.py、make_report.py、process_traces.py','量測與報告重現程式']]),
        '```bash\ncd /workspace/P78123011/MediaTek_2026_LoRA\nCUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \\\n/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv10/meta-llama--Meta-Llama-3-8B/overhead/benchmark.py\n```\n同名輸出會被覆寫。']
    (HERE/'overhead_report.md').write_text('\n\n'.join(sections))


def main():
    data={v:json.loads((HERE/f'{v}_summary.json').read_text()) for v in VARIANTS}
    c=gather(data)
    validate(data,c)
    ratios=relative(c)
    workloads=analytical(c)
    plots(c)
    report(data,c,ratios,workloads)
    assert (HERE/'overhead_report.md').read_text().count('```')%2==0
    (HERE/'report_source_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (HERE/'make_report.py',HERE/'process_traces.py',HERE/'benchmark.py',HERE/'measurement_core.py')},indent=2))
    print('PASS v10 coverage, storage, FLOPs and report checks')


if __name__=='__main__':
    main()
