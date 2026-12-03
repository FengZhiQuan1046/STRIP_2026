"""Shared v8 measurement routines, adapted for v10 INT8 dispatch accounting."""
import argparse
import contextlib
import csv
import gc
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import fisher_runtime
from strip_common import FactorizedLinear
from stripv8_packed import PackedLinear, PackedLoRA, quantize
from stripv10_packed import PackedLinear as Int8Linear
from stripv8_runtime import ATTENTION, TARGETS, calibrate_ffn

OUT = Path(__file__).resolve().parent
MODEL = 'meta-llama/Meta-Llama-3-8B'
CACHE = '/dataspace/P78123011/cache'
SHAPES = [(1, 128), (1, 512), (4, 128), (1, 2048)]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(v) for v in value)
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    return 0


def storage_key(tensor):
    return (str(tensor.device), tensor.untyped_storage().data_ptr())


def storage_bytes(tensors):
    seen = {}
    for tensor in tensors:
        seen[storage_key(tensor)] = tensor.untyped_storage().nbytes()
    return sum(seen.values())


def module_storage(module):
    return storage_bytes(list(module.parameters()) + list(module.buffers()))


def group(name):
    if '.self_attn' in name:
        return 'Attention'
    if '.mlp' in name:
        return 'MLP'
    if 'layernorm' in name or name == 'model.norm':
        return 'Norm'
    if name == 'model.embed_tokens':
        return 'Embedding'
    if name == 'lm_head':
        return 'LM_head'
    if 'rotary' in name:
        return 'RoPE'
    return 'Container_or_other'


def aggregate_boundary(name):
    return (name.endswith('.self_attn') or name.endswith('.mlp') or
            name.endswith('layernorm') or name in ('model.norm', 'model.embed_tokens', 'lm_head'))


def logical_mm_flops(module, inputs):
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return 0
    x = inputs[0]
    if isinstance(module, nn.Linear):
        return 2 * (x.numel() // x.shape[-1]) * module.in_features * module.out_features
    if isinstance(module, (PackedLinear, Int8Linear)):
        return 2 * (x.numel() // x.shape[-1]) * module.in_features * module.out_features
    if isinstance(module, FactorizedLinear):
        return 2 * (x.numel() // x.shape[-1]) * module.left.shape[1] * (module.left.shape[0] + module.right.shape[0])
    return 0


def percentiles(values):
    values = sorted(values)
    return dict(median=statistics.median(values), mean=statistics.mean(values),
                p95=values[math.ceil(.95 * len(values)) - 1], minimum=values[0],
                maximum=values[-1], stdev=statistics.pstdev(values), samples=values)


def optimizer_bytes(optimizer):
    return sum(t.numel() * t.element_size() for state in optimizer.state.values()
               for t in state.values() if isinstance(t, torch.Tensor)) if optimizer else 0


def load_model(variant):
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=CACHE, local_files_only=True,
                                               torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    load_seconds = time.perf_counter() - start
    setup = []
    if variant != 'bf16_plain':
        args = argparse.Namespace(mode='stripv8', lora_rank=32, lora_alpha=64, num_experts=8, topk=2,
                                  target_modules=list(TARGETS), adapter_path=None)
        model = fisher_runtime.install(model, args)
    model.eval().requires_grad_(False)
    if variant == 'bf16_matched_adapter':
        generator = torch.Generator().manual_seed(25252)
        for block in model.model.layers:
            for kind in ('up_proj', 'down_proj'):
                original = getattr(block.mlp, kind)
                setattr(block.mlp, kind, PackedLoRA(original.base_layer, original, 0, generator))
        del original
    if variant in ('v8', 'mlp_fp8_all'):
        generator = torch.Generator().manual_seed(25252)
        start = time.perf_counter()
        for block in model.model.layers:
            projections = [('up_proj', 0), ('down_proj', 1)]
            if variant == 'mlp_fp8_all':
                projections.append(('gate_proj', 0))
            for kind, axis in projections:
                original = getattr(block.mlp, kind)
                original_base = original if kind == 'gate_proj' else original.base_layer
                values, scale = quantize(original_base.weight, 1.)
                base = PackedLinear(values, scale, axis, original_base.bias, 'triton')
                replacement = base if kind == 'gate_proj' else PackedLoRA(base, original, 0, generator)
                setattr(block.mlp, kind, replacement)
        del original, original_base, values, scale, base, replacement
        cleanup()
        setup.append(dict(operation='all_layers_fp8_quantize_pack', seconds=time.perf_counter() - start,
                          clipping=1., calibrated=False))
    model.eval().requires_grad_(False)
    cleanup()
    return model, dict(load_seconds=load_seconds, setup=setup, model_storage_bytes=module_storage(model))


def batch(model, b, s):
    ids = torch.randint(100, min(30000, model.config.vocab_size), (b, s), device='cuda')
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids))


def inference(model, b, s):
    inputs = batch(model, b, s)
    def forward():
        return model(**inputs, use_cache=False)
    with torch.no_grad():
        for _ in range(3):
            output = forward()
            del output
        cleanup()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        gpu, wall = [], []
        for _ in range(12):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            tick = time.perf_counter()
            start.record()
            output = forward()
            end.record()
            torch.cuda.synchronize()
            gpu.append(start.elapsed_time(end))
            wall.append((time.perf_counter() - tick) * 1000)
            del output
        peak = torch.cuda.max_memory_allocated()
    row = dict(batch=b, sequence=s, tokens=b*s, gpu_ms=percentiles(gpu), wall_ms=percentiles(wall),
               baseline_allocated_bytes=baseline, peak_allocated_bytes=peak,
               incremental_peak_bytes=peak-baseline, reserved_bytes=torch.cuda.memory_reserved(),
               tokens_per_second=b*s/(statistics.median(wall)/1000))
    del inputs
    cleanup()
    return row


def decode(model, context):
    inputs = batch(model, 1, context)
    samples = []
    memory = []
    with torch.no_grad():
        for repeat in range(2):
            output = model(**inputs, use_cache=True)
            cache = output.past_key_values
            token = output.logits[:, -1].argmax(-1, keepdim=True)
            del output
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for step in range(32):
                mask = torch.ones((1, context+step+1), device='cuda', dtype=torch.long)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                output = model(input_ids=token, attention_mask=mask, past_key_values=cache, use_cache=True)
                end.record()
                torch.cuda.synchronize()
                if step >= 4:
                    samples.append(start.elapsed_time(end))
                token = output.logits[:, -1].argmax(-1, keepdim=True)
                cache = output.past_key_values
                del output
            memory.append(dict(baseline_with_cache_bytes=baseline,
                               peak_bytes=torch.cuda.max_memory_allocated(),
                               incremental_bytes=torch.cuda.max_memory_allocated()-baseline))
            del cache, token
            cleanup()
    del inputs
    cleanup()
    return dict(context=context, batch=1, generated_tokens=32, warmup_tokens=4,
                gpu_ms_per_token=percentiles(samples), memory=memory)


def trainable(model, scope):
    model.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if scope in ('full_backward', 'full_adamw'):
            parameter.requires_grad_(True)
        elif scope == 'lora_all':
            parameter.requires_grad_('lora_A' in name or 'lora_B' in name)
        else:
            parameter.requires_grad_((('.mlp.up_proj.' in name or '.mlp.down_proj.' in name) and
                                      any(key in name for key in ('lora_A', 'lora_B', '.a.', '.b.'))))
    return [p for p in model.parameters() if p.requires_grad]


def training(model, b, s, scope):
    parameters = trainable(model, scope)
    assert parameters
    optimizer = None if scope == 'full_backward' else torch.optim.AdamW(parameters, lr=2e-5, weight_decay=0)
    inputs = batch(model, b, s)
    labels = inputs['input_ids'].clone()
    rows = []
    model.eval()  # Recovery follows the runtime's deterministic eval-mode training.
    for step in range(7):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if step == 2:
            cleanup()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        tick = time.perf_counter()
        events[0].record()
        output = model(**inputs, labels=labels, use_cache=False)
        loss = output.loss
        events[1].record()
        loss.backward()
        events[2].record()
        if optimizer:
            optimizer.step()
        events[3].record()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-tick)*1000
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite benchmark loss')
        if step >= 2:
            rows.append(dict(forward_ms=events[0].elapsed_time(events[1]),
                             backward_ms=events[1].elapsed_time(events[2]),
                             optimizer_ms=events[2].elapsed_time(events[3]),
                             total_gpu_ms=events[0].elapsed_time(events[3]), wall_ms=elapsed,
                             baseline_bytes=baseline, peak_bytes=torch.cuda.max_memory_allocated(),
                             incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                             loss=loss.item(), gradient_bytes=sum(p.grad.numel()*p.grad.element_size()
                                                                for p in parameters if p.grad is not None)))
        del output, loss
    result = dict(batch=b, sequence=s, scope=scope, trainable_values=sum(p.numel() for p in parameters),
                  optimizer_state_bytes=optimizer_bytes(optimizer),
                  metrics={key:percentiles([row[key] for row in rows]) for key in rows[0] if key.endswith('_ms')},
                  peak_allocated_bytes=max(row['peak_bytes'] for row in rows),
                  samples=rows)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    del optimizer, parameters, inputs, labels
    cleanup()
    return result


class ModuleProfiler:
    def __init__(self, model):
        self.model = model
        self.records = []
        self.stack = []
        self.handles = []
        self.capture = {}
        self.saved_unique = {}
        self.backward_records = {}
        self.static_keys = {storage_key(t) for t in list(model.parameters())+list(model.buffers())}

    def enter(self, name, module, args, kwargs):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        row = dict(name=name or '<root>', type=type(module).__name__, group=group(name),
                   start=start, child_ms=0., before=torch.cuda.memory_allocated(),
                   input_bytes=tensor_bytes(args)+tensor_bytes(kwargs),
                   input_shapes=str([list(arg.shape) for arg in args if isinstance(arg,torch.Tensor)]),
                   static_storage_bytes=module_storage(module),
                   logical_leaf_matmul_flops=logical_mm_flops(module, args),
                   saved_tensor_reference_bytes=0, saved_activation_reference_bytes=0,
                   parent=self.stack[-1] if self.stack else None)
        self.stack.append(row)
        if name.startswith('model.layers.') or name in ('model.norm','lm_head','model.embed_tokens'):
            self.capture[name] = (module, args, kwargs)

    def leave(self, name, module, args, kwargs, output):
        row = self.stack.pop()
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        row.update(end=end, allocator_delta_bytes=torch.cuda.memory_allocated()-row['before'],
                   output_bytes=tensor_bytes(output))
        self.records.append(row)

    def pack_saved(self, tensor):
        if self.stack:
            row = self.stack[-1]
            size = tensor.numel()*tensor.element_size()
            row['saved_tensor_reference_bytes'] += size
            if storage_key(tensor) not in self.static_keys:
                row['saved_activation_reference_bytes'] += size
        if storage_key(tensor) not in self.static_keys:
            self.saved_unique[storage_key(tensor)] = tensor.untyped_storage().nbytes()
        return tensor

    def backward_enter(self, name, module, grad_output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.backward_records[name] = dict(start=event, grad_output_bytes=tensor_bytes(grad_output))

    def backward_leave(self, name, module, grad_input, grad_output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.backward_records[name].update(end=event, grad_input_bytes=tensor_bytes(grad_input))

    def install(self, backward=False):
        for name, module in self.model.named_modules():
            if backward and name.startswith('model.layers.'):
                self.handles.append(module.register_full_backward_pre_hook(
                    lambda module,grad_output,name=name: self.backward_enter(name,module,grad_output)))
                self.handles.append(module.register_full_backward_hook(
                    lambda module,grad_input,grad_output,name=name: self.backward_leave(name,module,grad_input,grad_output)))
            self.handles.append(module.register_forward_pre_hook(
                lambda module,args,kwargs,name=name: self.enter(name,module,args,kwargs), with_kwargs=True))
            self.handles.append(module.register_forward_hook(
                lambda module,args,kwargs,output,name=name: self.leave(name,module,args,kwargs,output), with_kwargs=True))

    def finish(self):
        torch.cuda.synchronize()
        for handle in self.handles:
            handle.remove()
        for row in self.records:
            row['inclusive_gpu_ms'] = row['start'].elapsed_time(row['end'])
            if row['parent'] is not None:
                row['parent']['child_ms'] += row['inclusive_gpu_ms']
        cleaned = []
        for row in self.records:
            item = {key:value for key,value in row.items() if key not in ('start','end','parent','before','child_ms')}
            backward = self.backward_records.get(row['name'])
            item['backward_inclusive_gpu_ms'] = (backward['start'].elapsed_time(backward['end'])
                                                 if backward and 'end' in backward else 0.)
            item['backward_grad_input_bytes'] = backward.get('grad_input_bytes', 0) if backward else 0
            item['backward_grad_output_bytes'] = backward.get('grad_output_bytes', 0) if backward else 0
            item['exclusive_gpu_ms'] = max(0., row['inclusive_gpu_ms']-row['child_ms'])
            cleaned.append(item)
        return cleaned


def gqa_forward_flops(query_shape, key_shape, value_shape, *args, **kwargs):
    b, heads, queries, width = query_shape
    keys, value_width = key_shape[-2], value_shape[-1]
    return 2*b*heads*queries*keys*(width+value_width)


def gqa_backward_flops(grad_shape, query_shape, key_shape, value_shape, *args, **kwargs):
    b, heads, queries, width = query_shape
    keys, value_width = key_shape[-2], value_shape[-1]
    # Flash/efficient SDPA recomputes QK, then computes dP,dV,dQ,dK.
    return 2*b*heads*queries*keys*(3*width+2*value_width)


def attention_flop_mapping():
    from torch.utils.flop_counter import flop_registry
    return {op: (gqa_backward_flops if 'backward' in str(op) else gqa_forward_flops)
            for op in flop_registry if 'attention' in str(op)}


def flop_counts(counter):
    return {name: {str(op):value for op,value in operations.items()}
            for name,operations in counter.get_flop_counts().items()}


def instrument(model, variant, s, scope):
    is_training = scope != 'inference'
    if is_training:
        trainable(model, scope)
    else:
        model.requires_grad_(False)
    inputs = batch(model, 1, s)
    if is_training:
        inputs['labels'] = inputs['input_ids'].clone()
    profiler = ModuleProfiler(model)
    profiler.install(backward=is_training)
    counter = FlopCounterMode(display=False, custom_mapping=attention_flop_mapping())
    with (torch.enable_grad() if is_training else torch.no_grad()), counter:
        with torch.autograd.graph.saved_tensors_hooks(profiler.pack_saved, lambda tensor:tensor):
            output = model(**inputs, use_cache=False)
        forward_counts = flop_counts(counter)
        if is_training:
            output.loss.backward()
        total_counts = flop_counts(counter)
    rows = profiler.finish()
    raw = dict(forward=forward_counts, forward_backward=total_counts,
               unique_saved_activation_storage_bytes=sum(profiler.saved_unique.values()))
    # v10 large-token kernels call F.linear: dispatch ALREADY counts that GEMM.
    # Add only packed leaf GEMMs missing from dispatch (fused <=16-token path).
    root_type = type(model).__name__
    missing_by_name = {}
    for row in rows:
        if row['type'] == 'PackedLinear':
            key = root_type + '.' + row['name']
            observed = sum(forward_counts.get(key, {}).values())
            missing_by_name[row['name']] = max(0, row['logical_leaf_matmul_flops'] - observed)
    missing = sum(missing_by_name.values())
    raw['triton_matmul_flops_added'] = missing
    raw['forward_matmul_attention_flops'] = sum(forward_counts.get('Global',{}).values()) + missing
    raw['forward_backward_matmul_attention_flops'] = sum(total_counts.get('Global',{}).values()) + missing
    root_type=type(model).__name__
    for row in rows:
        key = root_type if row['name']=='<root>' else root_type+'.'+row['name']
        module = model.get_submodule(row['name']) if row['name']!='<root>' else model
        count = row['output_bytes'] // 2
        row['estimated_elementwise_forward_flops'] = (4*count+2*(count//model.config.hidden_size)
                                                     if 'RMSNorm' in row['type'] else
                                                     4*count if row['type']=='SiLU' else 0)
        row['dispatch_backward_matmul_attention_flops'] = (sum(total_counts.get(key,{}).values()) -
                                                             sum(forward_counts.get(key,{}).values()))
        row['dispatch_forward_matmul_attention_flops'] = sum(forward_counts.get(key,{}).values())
        if missing:
            prefix = '' if row['name']=='<root>' else row['name']+'.'
            row['corrected_forward_matmul_attention_flops'] = row['dispatch_forward_matmul_attention_flops'] + sum(
                missing_by_name.get(candidate['name'], 0) for candidate in rows if candidate['type']=='PackedLinear' and
                (row['name']=='<root>' or candidate['name']==row['name'] or candidate['name'].startswith(prefix)))
        else:
            row['corrected_forward_matmul_attention_flops'] = row['dispatch_forward_matmul_attention_flops']
    stem=f'{variant}_s{s}_{scope}'
    write_json(OUT/f'{stem}_flops.json',raw)
    write_csv(OUT/f'{stem}_modules.csv',rows)
    groups=[]
    for kind in ('Attention','MLP','Norm','Embedding','LM_head'):
        selected=[row for row in rows if row['group']==kind and aggregate_boundary(row['name'])]
        groups.append(dict(group=kind, modules=len(selected),
                           inclusive_gpu_ms=sum(row['inclusive_gpu_ms'] for row in selected),
                           backward_inclusive_gpu_ms=sum(row['backward_inclusive_gpu_ms'] for row in selected),
                           backward_matmul_attention_flops=sum(row['dispatch_backward_matmul_attention_flops'] for row in selected),
                           static_storage_bytes=sum(row['static_storage_bytes'] for row in selected),
                           input_bytes_sum=sum(row['input_bytes'] for row in selected),
                           output_bytes_sum=sum(row['output_bytes'] for row in selected),
                           forward_matmul_attention_flops=sum(row['corrected_forward_matmul_attention_flops'] for row in selected)))
    write_csv(OUT/f'{stem}_groups.csv',groups)
    del output
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    cleanup()
    isolated=[]
    if not is_training:
        with torch.no_grad():
            for name,(module,args,kwargs) in profiler.capture.items():
                for _ in range(2):
                    result=module(*args,**kwargs)
                    del result
                torch.cuda.synchronize()
                baseline=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                samples=[]
                for _ in range(6):
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    result=module(*args,**kwargs)
                    end.record()
                    torch.cuda.synchronize()
                    samples.append(start.elapsed_time(end))
                    del result
                isolated.append(dict(name=name,type=type(module).__name__,group=group(name),
                                     median_gpu_ms=statistics.median(samples),p95_gpu_ms=max(samples),
                                     incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                                     static_storage_bytes=module_storage(module),
                                     samples_gpu_ms=json.dumps(samples),
                                     input_bytes=tensor_bytes(args)+tensor_bytes(kwargs)))
        write_csv(OUT/f'{stem}_isolated.csv',isolated)
    del profiler,inputs,counter
    cleanup()
    return dict(sequence=s,scope=scope,forward_matmul_attention_flops=raw['forward_matmul_attention_flops'],
                forward_backward_matmul_attention_flops=raw['forward_backward_matmul_attention_flops'],
                unique_saved_activation_storage_bytes=raw['unique_saved_activation_storage_bytes'],
                groups=groups)


def kernel_profile(model, variant, scope):
    import gzip
    import shutil
    from torch.profiler import profile, ProfilerActivity, record_function
    active = {}
    handles = []
    def enter(name, module, args):
        region = record_function('module::'+(name or '<root>'))
        region.__enter__()
        active[name] = region
    def leave(name, module, args, output):
        active.pop(name).__exit__(None, None, None)
    for name, module in model.named_modules():
        handles.append(module.register_forward_pre_hook(lambda module,args,name=name: enter(name,module,args)))
        handles.append(module.register_forward_hook(lambda module,args,output,name=name: leave(name,module,args,output)))
    training_scope = scope != 'inference'
    if training_scope:
        trainable(model,scope)
    inputs = batch(model,1,128)
    if training_scope:
        inputs['labels'] = inputs['input_ids'].clone()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA], record_shapes=True,
                 profile_memory=True, with_flops=False) as prof:
        with (torch.enable_grad() if training_scope else torch.no_grad()):
            output = model(**inputs,use_cache=False)
            if training_scope:
                with record_function('train_backward'):
                    output.loss.backward()
        torch.cuda.synchronize()
    for handle in handles:
        handle.remove()
    stem = f'{variant}_s128_{scope}'
    rows=[]
    for event in prof.key_averages():
        rows.append(dict(name=event.key,count=event.count,
                         cpu_total_us=event.cpu_time_total,self_cpu_us=event.self_cpu_time_total,
                         device_total_us=event.device_time_total,self_device_us=event.self_device_time_total,
                         allocated_net_bytes=event.device_memory_usage,
                         self_allocated_net_bytes=event.self_device_memory_usage))
    write_csv(OUT/f'{stem}_operators.csv',rows)
    kernels={}
    for event in prof.events():
        if event.device_type==torch.autograd.DeviceType.CUDA:
            kernels.setdefault(event.name,[]).append(event.time_range.elapsed_us())
    write_csv(OUT/f'{stem}_kernels.csv',[
        dict(name=name,count=len(values),total_us=sum(values),median_us=statistics.median(values),
             maximum_us=max(values)) for name,values in kernels.items()])
    trace=OUT/f'{stem}_trace.json'
    prof.export_chrome_trace(str(trace))
    with trace.open('rb') as source,gzip.open(str(trace)+'.gz','wb') as target:
        shutil.copyfileobj(source,target)
    trace.unlink()
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    del output,inputs,prof
    cleanup()


def preparation():
    results=[]
    model,info=load_model('bf16_lora')
    block=model.model.layers[0].mlp
    for tokens in (128,512):
        x=torch.randn(tokens,4096,device='cuda',dtype=torch.bfloat16)
        with torch.no_grad():
            target=block(x)
        record={'layer0':(torch.arange(tokens),x.cpu(),target.cpu())}
        args=argparse.Namespace(seed=25252,stripv8_no_joint_clipping=False,stripv8_recovery_rank=0)
        cleanup()
        baseline=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        packed,details=calibrate_ffn({'layer0':block},record,args,'triton')
        torch.cuda.synchronize()
        results.append(dict(operation='joint_clipping_25_pairs_one_mlp',tokens=tokens,
                            seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                            incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                            details=details))
        del x,target,packed,record
        cleanup()
        write_json(OUT/'preparation.json',results)
    return results


def run_variant(variant):
    torch.manual_seed(25252)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(4)
    if variant=='preparation':
        preparation()
        return
    model,info=load_model(variant)
    result=dict(variant=variant,model=MODEL,dtype='bfloat16',attention_backend='sdpa',
                info=info,inference=[],decode=[],training=[],instrumented=[])
    path=OUT/f'{variant}_summary.json'
    write_json(path,result)
    for b,s in SHAPES:
        print(variant,'inference',b,s,flush=True)
        result['inference'].append(inference(model,b,s))
        write_json(path,result)
    for s in (128,512):
        print(variant,'decode',s,flush=True)
        result['decode'].append(decode(model,s))
        write_json(path,result)
    for s in (128,512):
        print(variant,'module_profile_inference',s,flush=True)
        result['instrumented'].append(instrument(model,variant,s,'inference'))
        write_json(path,result)
    scopes=['full_backward','full_adamw'] if variant=='bf16_plain' else (['lora_all','recovery'] if variant=='bf16_lora' else ['recovery'])
    for scope in scopes:
        for b,s in ((1,128),(1,512),(4,128)):
            print(variant,'training',scope,b,s,flush=True)
            result['training'].append(training(model,b,s,scope))
            write_json(path,result)
        print(variant,'module_profile_training',scope,flush=True)
        result['instrumented'].append(instrument(model,variant,128,scope))
        write_json(path,result)
    print(variant,'kernel_profile_inference',flush=True)
    kernel_profile(model,variant,'inference')
    if variant != 'bf16_plain':
        print(variant,'kernel_profile_recovery',flush=True)
        kernel_profile(model,variant,'recovery')
    result['host_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    write_json(path,result)


def driver():
    import transformers
    import triton
    environment=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                     triton=triton.__version__,cuda=torch.version.cuda,platform=platform.platform(),
                     gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),
                     cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                     device_properties=str(torch.cuda.get_device_properties(0)),seed=25252,
                     model=MODEL,cache=CACHE,shapes=SHAPES,
                     timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'),
                     nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),
                     git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write_json(OUT/'environment.json',environment)
    variants=['bf16_plain','bf16_lora','bf16_matched_adapter','v8','mlp_fp8_all','preparation']
    statuses=[]
    for variant in variants:
        print('START',variant,flush=True)
        tick=time.perf_counter()
        process=subprocess.run([sys.executable,__file__,'--variant',variant],cwd=ROOT,
                               stdout=(OUT/f'{variant}_run.log').open('w'),stderr=subprocess.STDOUT)
        statuses.append(dict(variant=variant,returncode=process.returncode,seconds=time.perf_counter()-tick))
        write_json(OUT/'run_status.json',statuses)
        print('DONE',statuses[-1],flush=True)
        if process.returncode:
            print((OUT/f'{variant}_run.log').read_text()[-6000:],flush=True)
    write_json(OUT/'complete.json',dict(success=all(row['returncode']==0 for row in statuses)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('bf16_plain','bf16_lora','bf16_matched_adapter','v8','mlp_fp8_all','preparation'))
    args=parser.parse_args()
    if args.variant:
        run_variant(args.variant)
    else:
        driver()
