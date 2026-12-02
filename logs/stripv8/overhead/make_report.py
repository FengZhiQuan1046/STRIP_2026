"""Consolidate GPU1 measurements and write a reproducible overhead report."""
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
VARIANTS=['bf16_plain','bf16_lora','bf16_matched_adapter','v8','mlp_fp8_all']
LABELS={'bf16_plain':'原始 BF16','bf16_lora':'BF16 repo LoRA',
        'bf16_matched_adapter':'BF16 matched adapter','v8':'v8（完整 Attention＋FP8 Up/Down）',
        'mlp_fp8_all':'FP8 Gate/Up/Down'}
GiB=2**30


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(name,rows):
    if not rows:return
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with (HERE/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(value) for value in row)+' |' for row in rows])


def group_name(name):
    if '.self_attn' in name:return 'Attention'
    if '.mlp' in name:return 'MLP'
    if 'layernorm' in name or name=='model.norm':return 'Norm'
    if name=='model.embed_tokens':return 'Embedding'
    if name=='lm_head':return 'LM_head'
    return 'Other'


def boundary(name):
    return (name.endswith('.self_attn') or name.endswith('.mlp') or name.endswith('layernorm') or
            name in ('model.norm','model.embed_tokens','lm_head'))


def main():
    from process_traces import main as process_traces
    process_traces()
    datasets={variant:json.loads((HERE/f'{variant}_summary.json').read_text()) for variant in VARIANTS}
    statuses=json.loads((HERE/'run_status.json').read_text())
    assert all(row['returncode']==0 for row in statuses),statuses
    assert all(len(data['inference'])==4 and len(data['decode'])==2 and
               len(data['training'])==(6 if variant in ('bf16_lora','bf16_plain') else 3)
               for variant,data in datasets.items())
    inference_rows=[];training_rows=[];decode_rows=[];module_rows=[];group_rows=[]
    for variant,data in datasets.items():
        for row in data['inference']:
            inference_rows.append(dict(variant=variant,batch=row['batch'],sequence=row['sequence'],
                model_storage_GiB=data['info']['model_storage_bytes']/GiB,
                gpu_median_ms=row['gpu_ms']['median'],gpu_p95_ms=row['gpu_ms']['p95'],
                wall_median_ms=row['wall_ms']['median'],wall_stdev_ms=row['wall_ms']['stdev'],
                peak_allocated_GiB=row['peak_allocated_bytes']/GiB,
                incremental_peak_GiB=row['incremental_peak_bytes']/GiB,
                reserved_GiB=row['reserved_bytes']/GiB,tokens_per_second=row['tokens_per_second']))
        for row in data['training']:
            training_rows.append(dict(variant=variant,scope=row['scope'],batch=row['batch'],sequence=row['sequence'],
                trainable_values=row['trainable_values'],optimizer_state_GiB=row['optimizer_state_bytes']/GiB,
                gradient_GiB=row['samples'][0]['gradient_bytes']/GiB,
                forward_ms=row['metrics']['forward_ms']['median'],backward_ms=row['metrics']['backward_ms']['median'],
                optimizer_ms=row['metrics']['optimizer_ms']['median'],
                total_gpu_ms=row['metrics']['total_gpu_ms']['median'],
                wall_ms=row['metrics']['wall_ms']['median'],wall_p95_ms=row['metrics']['wall_ms']['p95'],
                peak_allocated_GiB=row['peak_allocated_bytes']/GiB))
        for row in data['decode']:
            decode_rows.append(dict(variant=variant,context=row['context'],
                median_ms_per_token=row['gpu_ms_per_token']['median'],p95_ms_per_token=row['gpu_ms_per_token']['p95'],
                tokens_per_second=1000/row['gpu_ms_per_token']['median'],
                peak_allocated_GiB=max(item['peak_bytes'] for item in row['memory'])/GiB,
                initial_cache_allocated_GiB=row['memory'][0]['baseline_with_cache_bytes']/GiB))
        for profile in data['instrumented']:
            sequence,scope=profile['sequence'],profile['scope']
            stem=f'{variant}_s{sequence}_{scope}'
            isolated={row['name']:row for row in read_csv(HERE/f'{stem}_isolated.csv')} if scope=='inference' else {}
            operators={row['name']:row for row in read_csv(HERE/f'{stem}_operators.csv')} if sequence==128 and (HERE/f'{stem}_operators.csv').exists() else {}
            kernel_path=HERE/f'{stem}_module_kernel_attribution.csv'
            kernel_modules={r['name']:r for r in read_csv(kernel_path)} if kernel_path.exists() else {}
            rows=read_csv(HERE/f'{stem}_modules.csv')
            for row in rows:
                item=dict(variant=variant,sequence=sequence,scope=scope,**row)
                iso=isolated.get(row['name'],{})
                item['isolated_forward_median_ms']=iso.get('median_gpu_ms','')
                item['isolated_incremental_peak_bytes']=iso.get('incremental_peak_bytes','')
                operator=operators.get('module::'+row['name'],{})
                kernel=kernel_modules.get(row['name'],{})
                item['profiler_forward_kernel_busy_us']=kernel.get('forward_kernel_busy_us','')
                item['profiler_backward_kernel_busy_us']=kernel.get('backward_kernel_busy_us','')
                item['profiler_exclusive_backward_kernel_us']=kernel.get('exclusive_backward_kernel_us','')
                item['profiler_forward_allocator_net_bytes']=operator.get('allocated_net_bytes','')
                module_rows.append(item)
            for group in profile['groups']:
                members=[row for row in rows if row['group']==group['group'] and boundary(row['name'])]
                iso_members=[isolated[row['name']] for row in members if row['name'] in isolated]
                kernel_members=[kernel_modules[row['name']] for row in members if row['name'] in kernel_modules]
                elementwise=sum(int(row['estimated_elementwise_forward_flops']) for row in members)
                group_rows.append(dict(variant=variant,sequence=sequence,scope=scope,group=group['group'],
                    module_count=group['modules'],storage_GiB=group['static_storage_bytes']/GiB,
                    forward_matmul_attention_flops=group['forward_matmul_attention_flops'],
                    backward_matmul_attention_flops=group.get('backward_matmul_attention_flops',0),
                    estimated_elementwise_flops=elementwise,
                    isolated_forward_sum_ms=sum(float(row['median_gpu_ms']) for row in iso_members) if iso_members else '',
                    isolated_incremental_peak_max_bytes=max(int(row['incremental_peak_bytes']) for row in iso_members) if iso_members else '',
                    profiler_forward_kernel_busy_ms=sum(float(row['forward_kernel_busy_us']) for row in kernel_members)/1000 if kernel_members else '',
                    profiler_backward_kernel_busy_ms=sum(float(row['backward_kernel_busy_us']) for row in kernel_members)/1000 if kernel_members else '',
                    saved_nonpersistent_storage_bytes_global=profile['unique_saved_activation_storage_bytes']))
    write_csv('inference_summary.csv',inference_rows)
    write_csv('training_summary.csv',training_rows)
    write_csv('decode_summary.csv',decode_rows)
    write_csv('module_metrics.csv',module_rows)
    write_csv('group_metrics.csv',group_rows)
    historical=[]
    for path in sorted((ROOT/'logs/stripv8').glob('*/stripv8_reasoning_fp8_bf16_20261201_041325_108354/logging_stripv8.log')):
        for line in path.read_text().splitlines():
            try: record=json.loads(line[line.index('{'):])
            except (ValueError,json.JSONDecodeError):continue
            if record.get('type')=='compression':historical.append(dict(task=path.parents[1].name,source=str(path.relative_to(ROOT)),**record))
    (HERE/'legacy_attention_factorization'/'historical_task_compression.json').write_text(json.dumps(historical,ensure_ascii=False,indent=2))
    hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            [ROOT/'stripv8_packed.py',ROOT/'stripv8_triton.py',ROOT/'stripv8_runtime.py',ROOT/'strip_common.py',
             ROOT/'models/lora_layer.py',HERE/'benchmark.py',HERE/'make_report.py',HERE/'process_traces.py']}
    (HERE/'source_sha256.json').write_text(json.dumps(hashes,indent=2))
    analytical_workloads(datasets,module_rows)
    plots(datasets,inference_rows,training_rows)
    write_report(datasets,inference_rows,training_rows,decode_rows,module_rows,group_rows,historical,statuses)
    print('Report and consolidated CSVs written; all measurement variants passed')


def analytical_workloads(datasets,modules):
    import math
    D,F,K,L,R=4096,14336,1024,32,32
    attention_values=L*(2*D*D+2*D*K)
    up_down_values=L*2*D*F
    attention_coeff=4*D*L
    rows=[]
    for variant,data in datasets.items():
        forward=next(p['forward_matmul_attention_flops'] for p in data['instrumented'] if p['scope']=='inference' and p['sequence']==128)
        delta_weights=0 if variant=='bf16_plain' else attention_values
        if variant=='bf16_lora':delta_weights+=up_down_values
        materialize_flops=2*R*delta_weights
        linear_per_token=(forward-materialize_flops-attention_coeff*128**2)/128
        packed=[r for r in modules if r['variant']==variant and r['sequence']==128 and r['scope']=='inference' and r['type']=='PackedLinear']
        packed_values=sum(int(r['logical_leaf_matmul_flops'])//(2*128) for r in packed)
        for batch,sequence,context,mode in [(1,128,128,'prefill'),(1,512,512,'prefill'),(4,128,128,'prefill'),(1,2048,2048,'prefill'),(1,1,129,'decode_after_128'),(1,1,513,'decode_after_512')]:
            tokens=batch*sequence
            attention=attention_coeff*batch*sequence*context
            logical=linear_per_token*tokens+materialize_flops+attention
            tile_rows=math.ceil(tokens/16)*16
            physical_packed=2*tile_rows*packed_values
            logical_packed=2*tokens*packed_values
            rows.append(dict(variant=variant,mode=mode,batch=batch,sequence=sequence,kv_length=context,
                             forward_logical_matmul_attention_flops=int(logical),
                             dense_delta_weight_materialization_flops=materialize_flops,
                             packed_matmul_logical_flops=logical_packed,
                             packed_matmul_padded_tile_flops=physical_packed,
                             padding_multiplier=(tile_rows/tokens if packed_values else 1),
                             decoded_weight_lane_evaluations=math.ceil(tokens/16)*packed_values,
                             scale_multiplications=math.ceil(tokens/16)*packed_values))
    write_csv('analytical_workloads.csv',rows)


def plots(datasets,inference_rows,training_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names=['BF16','BF16\nrepo LoRA','BF16\nmatched','v8\nFP8 Up/Down','FP8\nall MLP']
    colors=['#7b8794','#5c6bc0','#288c9b','#da9947','#bc773b']
    fig,axes=plt.subplots(1,3,figsize=(17,5.5))
    for ax,sequence in zip(axes[:2],(128,512)):
        rows=[next(row for row in inference_rows if row['variant']==variant and row['batch']==1 and row['sequence']==sequence) for variant in VARIANTS]
        ax.bar(names,[row['gpu_median_ms'] for row in rows],color=colors)
        ax.set_title(f'Prefill B=1 S={sequence}')
        ax.set_ylabel('Forward latency (ms)')
        ax.tick_params(axis='x',labelsize=8)
    rows=[next(row for row in inference_rows if row['variant']==variant and row['batch']==1 and row['sequence']==512) for variant in VARIANTS]
    axes[2].bar(names,[row['peak_allocated_GiB'] for row in rows],color=colors)
    axes[2].set_title('Prefill peak memory, B=1 S=512')
    axes[2].set_ylabel('PyTorch allocated (GiB)');axes[2].tick_params(axis='x',labelsize=8)
    fig.tight_layout();fig.savefig(HERE/'inference_comparison.png',dpi=180);plt.close(fig)
    matched=VARIANTS[1:]
    rows=[next(row for row in training_rows if row['variant']==variant and row['batch']==1 and row['sequence']==128 and row['scope']=='recovery') for variant in matched]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    positions=np.arange(len(rows));bottom=np.zeros(len(rows))
    for field,label,color in [('forward_ms','Forward','#547aa5'),('backward_ms','Backward','#a0bdd2'),('optimizer_ms','AdamW','#d7a958')]:
        values=np.array([row[field] for row in rows]);axes[0].bar(positions,values,bottom=bottom,label=label,color=color);bottom+=values
    axes[0].set_xticks(positions,names[1:],fontsize=8);axes[0].set_ylabel('Median component time (ms)')
    axes[0].set_title('Matched Up/Down LoRA training, B=1 S=128');axes[0].legend()
    axes[1].bar(names[1:],[row['peak_allocated_GiB'] for row in rows],color=colors[1:]);axes[1].tick_params(axis='x',labelsize=8)
    axes[1].set_ylabel('PyTorch allocated (GiB)');axes[1].set_title('Training step peak memory')
    fig.tight_layout();fig.savefig(HERE/'training_comparison.png',dpi=180);plt.close(fig)


def write_report(datasets,inf,train,dec,modules,groups,historical,statuses):
    env=json.loads((HERE/'environment.json').read_text())
    baseline=next(row for row in inf if row['variant']=='bf16_plain' and row['batch']==1 and row['sequence']==128)
    matched=next(row for row in inf if row['variant']=='bf16_matched_adapter' and row['batch']==1 and row['sequence']==128)
    quant=next(row for row in inf if row['variant']=='v8' and row['batch']==1 and row['sequence']==128)
    base_train=next(row for row in train if row['variant']=='bf16_matched_adapter' and row['scope']=='recovery' and row['batch']==1 and row['sequence']==128)
    quant_train=next(row for row in train if row['variant']=='v8' and row['scope']=='recovery' and row['batch']==1 and row['sequence']==128)
    text=[]
    add=text.append
    add('# STRIPv8 GPU1 inference 與 training overhead 報告\n')
    add('## 量測結果與適用範圍\n')
    add(f"僅量化 Up／Down 相對於匹配相同 adapter 計算方式的 BF16，在 B=1、S=128 的 forward latency 為 {quant['gpu_median_ms']:.3f} ms，相對 {matched['gpu_median_ms']:.3f} ms 為 {quant['gpu_median_ms']/matched['gpu_median_ms']:.2f} 倍。推論峰值為 {quant['peak_allocated_GiB']:.3f} GiB，相對 {matched['peak_allocated_GiB']:.3f} GiB 減少 {(1-quant['peak_allocated_GiB']/matched['peak_allocated_GiB'])*100:.2f}%。同樣 scope 的 recovery step 為 {quant_train['total_gpu_ms']:.3f} ms，相對 BF16 的 {base_train['total_gpu_ms']:.3f} ms 為 {quant_train['total_gpu_ms']/base_train['total_gpu_ms']:.2f} 倍，峰值則由 {base_train['peak_allocated_GiB']:.3f} GiB 變成 {quant_train['peak_allocated_GiB']:.3f} GiB。\n")
    add('本版 v8 定義為完整 Attention、FP8 Up/Down 兩路 BF16 forward 與 Up/Down LoRA recovery。原先誤標的 Attention factorization 50%／95% 實驗已移至 `legacy_attention_factorization`。目前 `v8_*` 數據原本以 `mlp_fp8_*` 名稱實測，改名後保留原始量測數值。這條執行路徑與修正後 v8 的 FFN kernels、adapter 與 recovery 計算相同。\n')
    add('本次模型使用相同 pretrained Llama-3-8B、固定 seed、synthetic token shapes 與 clipping=1，在實體 GPU1 依序以獨立程序量測。既有 scores-only run 未保存 trained adapter checkpoint，因此此處衡量相同架構與計算路徑的 overhead。主比較涵蓋 v8、全 MLP FP8 對照、原始 BF16 及兩種 BF16 LoRA 對照。\n')
    add('## 硬體、軟體與量測設定\n')
    add(table(['項目','設定'],[
        ['量測起始時間（Asia/Taipei）',env['timestamp']],['GPU',env['gpu']],['GPU index','實體 GPU1，程序內 CUDA device 0'],
        ['模型',env['model']],['Torch',env['torch']],['CUDA runtime',env['cuda']],
        ['Transformers',env['transformers']],['Triton',env['triton']],
        ['dtype / Attention','BF16 / SDPA，GQA 32 Q heads、8 KV heads'],
        ['模型尺寸','32 layers，hidden 4096，intermediate 14336，vocab 128256'],
        ['LoRA','rank 32，alpha 64，Q/K/V/O/Up/Down；warmup updates 後計時'],
        ['矩陣乘法','FP32 reference 停用 TF32；Triton 使用 BF16 dot、FP32 accumulation'],
        ['prefill shapes','B×S = 1×128、1×512、4×128、1×2048；輸出所有位置 logits'],
        ['推論樣本','3 次 warmup，12 次正式量測，CUDA events 加同步 wall clock'],
        ['decode','B=1，初始 context 128／512；每輪 32 tokens，略過前 4，重複 2 輪'],
        ['training','2 次 warmup，5 次正式 steps；microbatch 單步，無 gradient accumulation／checkpointing'],
        ['optimizer','AdamW lr 2e-5，weight decay 0；state dtype 沿用實際 BF16 參數，無 FP32 master copy'],
        ['full backward / full AdamW','另測全 BF16 參數反傳，以及含 default AdamW 的完整 step，與 LoRA scope 分開解讀'],
        ['記憶體','GiB = 2^30 bytes；torch.cuda.memory_allocated/max_memory_allocated'],
        ['控制項','單程序、單 GPU、無 torch.compile／CUDA graphs／adapter merge；沒有鎖定 GPU clocks']]))
    add('\n`environment.json` 包含 driver、GPU properties 與執行快照，`source_sha256.json` 記錄量測程式與 v8 關鍵來源檔 hash。其他 GPU 仍有任務，CPU／記憶體頻寬及功耗環境可能有變動。所有 median、p95、raw samples 均保留供重查。\n')
    add('## 比較設定\n')
    add(table(['variant','權重／計算方式','用途'],[
        ['bf16_plain','原始 BF16 LLM，無 adapter','原始模型推論與 full-backward 參考'],
        ['bf16_lora','repo 原始 LoRA forward','保留目前訓練入口的真實行為'],
        ['bf16_matched_adapter','BF16 Up/Down，使用 v8 相同 B(Ax) update','隔離 FP8 儲存與解碼成本的配對基準'],
        ['v8','Up/Down FP8、Gate BF16、Attention 完整、低秩 adapter','目前 v8 的 inference／recovery 執行路徑'],
        ['mlp_fp8_all','Gate/Up/Down 全部 FP8，Attention 完整','補充常見的全 MLP quantization 範圍']]))
    add('\n### LoRA 實作造成的額外成本\n')
    add('本 repo 的 `models/lora_layer.py` 先做 `B @ A`，建立完整 dense ΔW，再用 `F.linear(x, ΔW)`。這會在每次 forward 計算與配置完整 ΔW。v8 的 `PackedLoRA` 對 Up／Down 使用 `B(Ax)`。因此 BF16 repo LoRA 與 FP8 模型的差異同時包含 adapter 的計算方式改變。新增的 matched adapter baseline 保留 Attention 的 repo LoRA，只把 BF16 Up／Down 換成與 v8 相同的低秩 update，以便量化比較。\n')
    add('實作位置包括 [repo LoRA](/workspace/P78123011/MediaTek_2026_LoRA/models/lora_layer.py:737)、[PackedLoRA](/workspace/P78123011/MediaTek_2026_LoRA/stripv8_packed.py:88) 與 [FP8 kernel](/workspace/P78123011/MediaTek_2026_LoRA/stripv8_triton.py:16)。\n')
    add('## 整體 inference\n')
    add('以下為無 hooks、無 FLOPs counter 的正式量測，包含所有 Transformer layers 與 LM head。Prefill 使用 `use_cache=False`。\n')
    add(table(['設定','B','S','GPU median ms','GPU p95 ms','wall median ms','tokens/s','weight GiB','peak GiB','額外 peak GiB'],[
        [LABELS[r['variant']],r['batch'],r['sequence'],f"{r['gpu_median_ms']:.3f}",f"{r['gpu_p95_ms']:.3f}",f"{r['wall_median_ms']:.3f}",f"{r['tokens_per_second']:.1f}",f"{r['model_storage_GiB']:.3f}",f"{r['peak_allocated_GiB']:.3f}",f"{r['incremental_peak_GiB']:.3f}"] for r in inf]))
    add('\n![Inference comparison](inference_comparison.png)\n')
    add('### 相對 overhead\n')
    ratios=[]
    for r in inf:
        if r['batch']!=1 or r['sequence'] not in (128,512):continue
        original=next(x for x in inf if x['variant']=='bf16_plain' and x['batch']==1 and x['sequence']==r['sequence'])
        paired=next(x for x in inf if x['variant']=='bf16_matched_adapter' and x['batch']==1 and x['sequence']==r['sequence'])
        quantized=next(x for x in inf if x['variant']=='mlp_fp8_all' and x['batch']==1 and x['sequence']==r['sequence'])
        ratios.append(dict(variant=r['variant'],sequence=r['sequence'],latency_vs_original=r['gpu_median_ms']/original['gpu_median_ms'],
                           latency_vs_matched=r['gpu_median_ms']/paired['gpu_median_ms'],latency_vs_all_mlp_fp8=r['gpu_median_ms']/quantized['gpu_median_ms'],
                           peak_reduction_vs_original_pct=(1-r['peak_allocated_GiB']/original['peak_allocated_GiB'])*100))
    write_csv('relative_overhead.csv',ratios)
    add(table(['設定','S','latency / 原始 BF16','latency / matched BF16','latency / 全 MLP FP8','peak 相對原始 BF16 減少 %'],[
        [LABELS[r['variant']],r['sequence'],f"{r['latency_vs_original']:.3f}×",f"{r['latency_vs_matched']:.3f}×",f"{r['latency_vs_all_mlp_fp8']:.3f}×",f"{r['peak_reduction_vs_original_pct']:.2f}"] for r in ratios]))
    add('\n### KV-cache decode\n')
    add('Decode 的 context 會隨輸出的 32 tokens 增長。下列是排除每輪前 4 tokens 的 56 個樣本，peak 包含 model weights、KV cache 及該輪臨時 tensors。\n')
    add(table(['設定','初始 context','median ms/token','p95 ms/token','tokens/s','peak GiB'],[
        [LABELS[r['variant']],r['context'],f"{r['median_ms_per_token']:.3f}",f"{r['p95_ms_per_token']:.3f}",f"{r['tokens_per_second']:.2f}",f"{r['peak_allocated_GiB']:.3f}"] for r in dec]))
    add('\n## 整體 training\n')
    add('`lora_all` 更新 Q/K/V/O/Up/Down 的 LoRA，對應初始 fit。`recovery` 僅更新 Up/Down LoRA，對應目前 v8 預設 recovery scope。所有 scope 均使用 task-style causal LM loss，包含 LM head 與 cross-entropy。每個 variant 的正式 training 量測獨立於 instrumentation。分項 median 相加可能與 total median 略有不同。\n')
    add(table(['設定','scope','B','S','forward ms','backward ms','AdamW ms','總 GPU ms','wall ms','peak GiB','optimizer GiB'],[
        [LABELS[r['variant']],r['scope'],r['batch'],r['sequence'],f"{r['forward_ms']:.3f}",f"{r['backward_ms']:.3f}",f"{r['optimizer_ms']:.3f}",f"{r['total_gpu_ms']:.3f}",f"{r['wall_ms']:.3f}",f"{r['peak_allocated_GiB']:.3f}",f"{r['optimizer_state_GiB']:.3f}"] for r in train]))
    add('\n![Training comparison](training_comparison.png)\n')
    add('`bf16_plain/full_backward` 僅反傳，`bf16_plain/full_adamw` 加上完整 AdamW step。後者實際建立全模型的 BF16 optimizer states，峰值包含 optimizer 暫存。這兩個 scope 更新約 80 億參數，對量化與 recovery 的配對結論，使用相同 Up/Down LoRA scope 的 BF16 matched adapter。\n')
    add('### Training 的 saved tensors 與梯度\n')
    saved=[]
    for v,data in datasets.items():
        for p in data['instrumented']:
            if p['scope']=='inference':continue
            row=next(r for r in train if r['variant']==v and r['scope']==p['scope'] and r['batch']==1 and r['sequence']==128)
            saved.append([LABELS[v],p['scope'],f"{row['trainable_values']:,}",f"{row['gradient_GiB']:.3f}",f"{p['unique_saved_activation_storage_bytes']/GiB:.3f}"])
    add(table(['設定','scope','可訓練參數量','gradient GiB','saved 非持久 tensors GiB'],saved))
    add('\nSaved 數據是 autograd 保存過的非持久 storage 去重總量，包含 activations、解碼權重與 dense ΔW 等暫存。它累積整個 forward 中保存過的 storage，沒有做 live-range peak 分析，不能與 weight、gradient、optimizer 相加當成訓練峰值。\n')
    add('Recovery 使用 differentiable reference，會將 FP8 權重解碼、捨入成 BF16，再提升成 FP32 做兩路乘加。需要輸入梯度的層會為 backward 保存這些浮點 tensors，因此 inference 的權重儲存優勢不會直接等比例轉成 recovery peak 優勢。FP32 reference 停用 TF32，SGEMM 路徑與 BF16 Tensor Core 路徑的 latency 也不同。\n')
    add('## FLOPs 定義與整體數據\n')
    add('以一次乘法加一次加法為 2 FLOPs，使用 PyTorch dispatch 計算 GEMM／BMM／SDPA。補上 GQA 的 Q/KV-head 維度支援，並對 dispatch 無法看到的 Triton packed matmul 加回解析值。這裡的 FLOPs 是邏輯 matmul＋attention 運算量，沒有計入所有轉型、量化、位元操作、padding 和逐元素操作。Norm 的逐元素估值另列。數據單位 T FLOPs 表示 10^12 次運算。\n')
    add('Fused causal SDPA 採 dense-equivalent FLOPs，按完整 S×S 計數。實際 kernel 可能跳過 causal 上三角，因此這個數值與硬體真正執行的指令數不同。報告提供 logical FLOPs 與 latency，兩者不能互相替代。\n')
    flops=[]
    for v,data in datasets.items():
        for p in data['instrumented']:
            flops.append([LABELS[v],p['scope'],p['sequence'],f"{p['forward_matmul_attention_flops']/1e12:.6f}",f"{(p['forward_backward_matmul_attention_flops']-p['forward_matmul_attention_flops'])/1e12:.6f}",f"{p['forward_backward_matmul_attention_flops']/1e12:.6f}"])
    add(table(['設定','scope','S','forward T FLOPs','backward T FLOPs','合計 T FLOPs'],flops))
    add('\n### 解析關係\n')
    add(r'''令 T=B×S、hidden width D、intermediate width F，Attention 的 KV width 為 K。

- Dense projection 的 matmul FLOPs 為 $2T N_{in}N_{out}$。
- Gate／Up／Down backbone 總計為 $6TDF$。FP8 儲存維持完整寬度，邏輯 matmul FLOPs 相同。
- 低秩 LoRA update `B(Ax)` 為 $2Tr(N_{in}+N_{out})$。
- Repo materialized update `linear(x, B@A)` 為 $2rN_{in}N_{out}+2TN_{in}N_{out}$，另有 scale／加總。
- Dense-equivalent SDPA forward 為 $4BH_qS_qS_kd$。Fused backward 計數包含一次 QK 重算與 dP/dV/dQ/dK 的四次乘法。
- RMSNorm 估計為每 row $4D+2$ FLOPs，將 rsqrt 視為一次操作。不同硬體指令實作會有差異。

v8 保留原始 Attention projections，量化影響集中在 Up/Down backbone、解碼與 adapter 計算。
''')
    add('### Packed kernel 的 tile padding 與解碼工作量\n')
    add('Triton 使用 BM=16、BN=32、BK=32。模型的 projection widths 均能整除對應 tile，prefill 的 M=128／512／2048 沒有 M padding。單 token decode 的 M=1 仍執行 M=16 的 tensor-core tile，packed projection 的 padded matmul 工作量因此為 logical matmul 的 16 倍。這個倍率只作用於 packed projection，整個模型還有 Attention、Gate、adapter 和 LM head。\n')
    analytical=read_csv(HERE/'analytical_workloads.csv')
    add(table(['設定','工作負載','logical forward G FLOPs','packed logical G FLOPs','packed padded G FLOPs','解碼 lanes ×10⁹'],[
        [LABELS[r['variant']],r['mode'],f"{int(r['forward_logical_matmul_attention_flops'])/1e9:.3f}",f"{int(r['packed_matmul_logical_flops'])/1e9:.3f}",f"{int(r['packed_matmul_padded_tile_flops'])/1e9:.3f}",f"{int(r['decoded_weight_lane_evaluations'])/1e9:.3f}"]
        for r in analytical if r['batch']=='1' and r['mode'] in ('prefill','decode_after_128') and r['sequence'] in ('128','1')]))
    add('\n每個 M tile 都會解碼對應的權重 tile，所以 decode／scale 工作隨 ceil(M/16) 重複。Lane evaluations 與 padded matmul 是根據目前 kernel tile 的解析估計，未把 bit operations 或 exp2 精確換算成硬體 FLOPs，也未將 weight load requests 視為 DRAM traffic。詳細推導值見 `analytical_workloads.csv`。\n')
    add('\n## Attention／MLP／Norm 分組\n')
    add('以下以 B=1、S=128 inference 比較。每個 group 只加總互不包含的頂層 Attention、MLP、Norm；Embedding 和 LM head 分開列出。Global FLOPs 還包括獨立 RoPE module 的 frequency outer product，S=128 為 16,384 FLOPs、S=512 為 65,536 FLOPs，該項另見逐模組 CSV。`isolated sum` 是各模組獨立呼叫的 median 加總，包含小型呼叫的 launch／同步環境，與完整 forward pipeline 的時間不同。`kernel busy` 是 profiler 內屬於該 group 的 GPU kernel duration 加總，排除 CPU enqueue 間隙。\n')
    add(table(['設定','group','數量','weights GiB','forward T FLOPs','isolated sum ms','kernel busy ms','最大單模組額外 peak MiB'],[
        [LABELS[r['variant']],r['group'],r['module_count'],f"{r['storage_GiB']:.4f}",f"{r['forward_matmul_attention_flops']/1e12:.6f}",f"{r['isolated_forward_sum_ms']:.3f}" if r['isolated_forward_sum_ms']!='' else '—',f"{r['profiler_forward_kernel_busy_ms']:.3f}" if r['profiler_forward_kernel_busy_ms']!='' else '—',f"{r['isolated_incremental_peak_max_bytes']/2**20:.2f}" if r['isolated_incremental_peak_max_bytes']!='' else '—'] for r in groups if r['sequence']==128 and r['scope']=='inference']))
    add('\nNorm 的 dispatch matmul FLOPs 為零，Norm 本身仍有 reduction、轉型、rsqrt 與乘法。65 個 RMSNorm 的逐元素 FLOPs 估值約為 '+f"{65*(4*128*4096+2*128)/1e6:.3f}"+' million。模組級 CSV 保存此估值。\n')
    add('### Recovery 模組的 forward／backward kernel 時間\n')
    add('以下是 B=1、S=128、相同 Up/Down LoRA trainable scope 的實際 kernel busy duration。Backward 透過 autograd sequence number 歸屬，沒有把凍結邊界的 hook interval 當作完整反傳時間。Cross-entropy、loss 與少量 gradient accumulation kernel 可能歸屬 root 或未歸屬，這些部分保留在 raw attribution。\n')
    add(table(['設定','group','forward T FLOPs','backward T FLOPs','forward kernel ms','backward kernel ms'],[
        [LABELS[r['variant']],r['group'],f"{r['forward_matmul_attention_flops']/1e12:.6f}",f"{r['backward_matmul_attention_flops']/1e12:.6f}",f"{r['profiler_forward_kernel_busy_ms']:.3f}" if r['profiler_forward_kernel_busy_ms']!='' else '—',f"{r['profiler_backward_kernel_busy_ms']:.3f}" if r['profiler_backward_kernel_busy_ms']!='' else '—']
        for r in groups if r['sequence']==128 and r['scope']=='recovery']))
    add('\n')
    add('### 第一個 Transformer block 的細部例子\n')
    wanted=['model.layers.0.input_layernorm','model.layers.0.self_attn.q_proj',
            'model.layers.0.self_attn.k_proj','model.layers.0.self_attn.v_proj','model.layers.0.self_attn.o_proj',
            'model.layers.0.post_attention_layernorm','model.layers.0.mlp.gate_proj',
            'model.layers.0.mlp.up_proj','model.layers.0.mlp.down_proj']
    selected=[r for r in modules if r['scope']=='inference' and r['sequence']==128 and r['name'] in wanted and r['variant'] in ('bf16_plain','bf16_matched_adapter','v8','mlp_fp8_all')]
    add(table(['設定','模組','weights MiB','matmul G FLOPs','isolated ms','額外 peak MiB'],[
        [LABELS[r['variant']],r['name'].replace('model.layers.0.',''),f"{int(r['static_storage_bytes'])/2**20:.3f}",f"{int(r['corrected_forward_matmul_attention_flops'])/1e9:.4f}",f"{float(r['isolated_forward_median_ms']):.4f}" if r['isolated_forward_median_ms']!='' else '—',f"{int(r['isolated_incremental_peak_bytes'])/2**20:.3f}" if r['isolated_incremental_peak_bytes']!='' else '—'] for r in selected]))
    add('\n完整 32 層，包括 decoder layer、q/k/v/o、gate/up/down、base_layer、LoRA 子模組、activation、norm、embedding、rotary 與 LM head 的原始資料，見 `module_metrics.csv` 和各個 `_modules.csv`／`_isolated.csv`。只有實際 forward 被呼叫的子模組會出現在資料中，repo materialized LoRA 的 A/B 透過 `.weight` 直接計算，故其 A/B 模組本身沒有 forward event。父／子模組的 inclusive FLOPs、storage、時間不可全部相加。\n')
    add('## Kernel 與 memory attribution\n')
    add('`*_operators.csv` 保存 CPU 端 ATen 與 module region 的 count、CPU time、附著 GPU time、net allocator bytes。`*_kernels.csv` 保存 CUDA kernel 名稱、呼叫次數與 duration。`*_trace.json.gz` 是可解壓後用 Perfetto／Chrome trace viewer 檢視的原始時間線。彙總的 kernel busy 使用 trace 中 `cat=kernel` 的實際 kernel events，藉 CUDA runtime／driver launch correlation 回查 CPU module region。Backward 再以 autograd sequence number 對應 forward owner。GPU tracing annotations 另有同名事件，已排除，避免覆蓋 CPU region 或重複計入 kernel。\n')
    kernel_summary=[]
    for v in VARIANTS:
        for scope in ('inference','recovery'):
            path=HERE/f'{v}_s128_{scope}_kernels.csv'
            if not path.exists():continue
            rows=read_csv(path);busy=sum(float(r['total_us']) for r in rows)
            kernel_summary.append([LABELS[v],scope,sum(int(r['count']) for r in rows),f'{busy/1000:.3f}',len(rows)])
    add(table(['設定','scope','CUDA event/kernel count','busy sum ms','kernel names'],kernel_summary))
    add('\n`allocator_delta_bytes` 與 profiler net memory 可以為負值，代表該 region 釋放了先前 tensor。它們不是 allocation traffic 或局部 peak。局部 peak 使用移除 profiling hooks 後、實際 captured inputs 的 isolated forward 重新 reset peak 量測。各模組 isolated peak 的 baseline 包含既存 model 與 captured inputs，因此此欄只報該呼叫額外需要的 allocated memory，不能加總成模型峰值。Reserved memory 會包含 caching allocator 保留區，也另存於 inference summary。\n')
    add('`_modules.csv` 的 CUDA hook intervals 在 FLOPs dispatch instrumentation 下包含較多 Python enqueue 間隙，供追蹤呼叫階層。報告的模組 latency 使用 isolated 與 profiler kernel busy 數據。Backward hook interval 在 frozen-input 邊界可能於 output gradient 到達時就結束，因此此欄也不作實際 module backward latency 的結論。整體 backward latency 使用無 hooks 的正式量測，模組 backward FLOPs 來自 dispatch。`module_metrics.csv` 的 `profiler_backward_kernel_busy_us` 則使用 sequence／launch correlation 歸屬實際 kernels，未能歸屬的部分明列在 `_module_kernel_attribution.csv` 和 `trace_validation.json`。\n')
    add('## 一次性量化與校準 overhead\n')
    prep=json.loads((HERE/'preparation.json').read_text())
    add(table(['操作','形狀／tokens','實測秒數','額外 peak GiB'],[
        [r['operation'],str(r.get('shape',r.get('tokens',''))),f"{r['seconds']:.4f}",f"{r['incremental_peak_bytes']/GiB:.4f}"] for r in prep]))
    setup_rows=[]
    for v,data in datasets.items():
        setup_rows.append([LABELS[v],'pretrained load + transfer',f"{data['info']['load_seconds']:.4f}"])
        for r in data['info']['setup']:setup_rows.append([LABELS[v],r['operation'],f"{r['seconds']:.4f}"])
    add('\n'+table(['設定','操作','實測秒數'],setup_rows))
    add('\n單 block clipping 測試實際呼叫 production `calibrate_ffn`，遍歷 5×5 clipping grid，包含實際的 Gate、adapter 與 FP8 reference forward。這些輸入為 synthetic hidden activations，校準誤差只作數值檢查。\n')
    add('全模型 conversion timing 包含逐層 FP8 quantize／pack。Production v8 另外收集 guide activations，做 25-pair FFN 校準，再進行最多 100 次 Up/Down LoRA recovery。完整準備成本需加上資料收集、校準、recovery 與評估時間。\n')
    for r in prep:
        if r['operation']=='joint_clipping_25_pairs_one_mlp':
            add(f"單 block、{r['tokens']} tokens 校準為 {r['seconds']:.3f} 秒。若僅按 32 blocks 線性外推，約為 {r['seconds']*32:.1f} 秒；這是外推值，未包含資料收集、搬移、Attention 搜尋與實際各層差異。\n")
    add('## 歷史資料\n')
    add('先前含 Attention factorization 的量測與舊任務 compression records，已移至 [legacy_attention_factorization](legacy_attention_factorization/README.md)。它們不屬於目前 v8 的主比較。\n')
    add('\n## 驗證、限制與重現\n')
    add('各 variant 的程序均正常結束，summary 覆蓋四種 prefill shape、兩種 decode context、三種 training shape，以及 B=1、S=128／512 的逐模組 inference 與 S=128 的 training dispatch。量測中 loss 有檢查 finite。`run_status.json` 記錄程序退出碼與已捕捉的執行秒數，補跑的 matched adapter 程序未另捕捉整體 wall duration。\n')
    add('這次使用可重現的 synthetic tokens，clipping 固定 1，LoRA 正常初始化並經短暫 warmup updates，因此數值分佈與 task-trained checkpoint 不同。量測未包含 task accuracy evaluation。Latency、memory 的結論適用於此實作、架構、shapes、backend、GPU 與訓練 scope。NLG 按既有指示在 BF16 訓練與評估後結束。本報告的 v8／recovery 對應 reasoning 的 FFN 量化與 recovery 路徑。\n')
    add('BF16 全參數訓練分別列出只有 backward 與包含 AdamW 的兩種 scope。LoRA training 也包含 AdamW。CPU RSS 是各 variant 主 profiling 程序的 host 高水位，包含載入模型和 profiling，不能視為穩態訓練 host memory。GPU 數據沒有包含其他程序、driver 保留與 CPU shadows，亦未測多 GPU communication、磁碟 checkpoint I/O、gradient checkpointing、mixed-precision master weights或 optimizer offload。\n')
    add(table(['設定','host peak RSS GiB'],[[LABELS[v],f"{datasets[v]['host_peak_rss_bytes']/GiB:.3f}"] for v in VARIANTS]))
    add('\n重現需在相同環境設定 GPU1，完整量測約為各 variant 執行秒數加總，包含 profiler 與 warmup。下列命令會重寫本資料夾的同名結果。\n')
    add('```bash\ncd /workspace/P78123011/MediaTek_2026_LoRA\nCUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \\\n/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv8/overhead/benchmark.py\n/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv8/overhead/make_report.py\n```\n')
    add('### 檔案索引\n')
    add(table(['檔案','內容'],[
        ['[inference_summary.csv](inference_summary.csv)','各 variant／shape 的無 instrumentation forward latency、memory、throughput'],
        ['[training_summary.csv](training_summary.csv)','forward、backward、optimizer、gradient、optimizer state、training peak'],
        ['[decode_summary.csv](decode_summary.csv)','KV-cache per-token latency 與 memory'],
        ['[analytical_workloads.csv](analytical_workloads.csv)','不同 prefill／decode shapes 的邏輯 FLOPs、tile padding 與解碼工作量'],
        ['[module_metrics.csv](module_metrics.csv)','所有層各模組的 FLOPs、storage、isolated latency／peak 與 profiler attribution'],
        ['[group_metrics.csv](group_metrics.csv)','Attention、MLP、Norm、Embedding、LM head 分組'],
        ['`*_summary.json`','raw timing samples、p95、stdev、phase configuration 與 memory'],
        ['`*_flops.json`','forward／forward+backward 每個 module 與 operator 的 dispatch FLOPs'],
        ['`*_isolated.csv`','每個實際被呼叫的 layer 子模組獨立 forward samples 與局部 peak'],
        ['`*_operators.csv`、`*_kernels.csv`、`*_trace.json.gz`','operator、CUDA kernel 與原始時間線'],
        ['[preparation.json](preparation.json)','25-pair FFN joint calibration overhead'],
        ['[legacy_attention_factorization](legacy_attention_factorization/README.md)','排除於 v8 主比較的歷史實驗'],
        ['[validation.json](validation.json)','案例覆蓋、samples、source hash、分組加 RoPE 的 FLOPs 守恆檢查'],
        ['[trace_validation.json](trace_validation.json)','實際 kernel 歸屬與總時間守恆檢查'],
        ['`*_module_kernel_attribution.csv`、`*_kernel_launch_attribution.csv`','forward／backward kernel 歸屬及各次 launch 的直接 owner'],
        ['[environment.json](environment.json)、[source_sha256.json](source_sha256.json)','環境、硬體、來源 hash'],
        ['[benchmark.py](benchmark.py)、[process_traces.py](process_traces.py)、[make_report.py](make_report.py)','可重現量測與報告產生程式']]))
    (HERE/'overhead_report.md').write_text('\n\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    main()
