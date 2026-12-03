"""GPU1 ver10 overhead: real M2--M8, BF16 fit, no pruning or recovery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
import torch
import transformers
import triton
from transformers import AutoModelForCausalLM
import measurement_core as core
import fisher_runtime
import stripv10_runtime as runtime
from stripv10_packed import PackedLinear, PackedEmbedding, quantize

VARIANTS = ['bf16_plain', 'bf16_lora', 'mlp_int8_only', 'v10_int8plus']
RANK = 16  # match the current GPU2 NLG launch, alpha=64


def fresh_lora():
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(core.MODEL, cache_dir=core.CACHE, local_files_only=True,
                                                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    args = argparse.Namespace(mode='stripv10', lora_rank=RANK, lora_alpha=64, num_experts=8, topk=2,
                              target_modules=list(runtime.TARGETS), adapter_path=None)
    fisher_runtime.install(model, args)
    model.eval().requires_grad_(False)
    core.cleanup()
    return model, dict(load_seconds=time.perf_counter()-start, setup=[], rank=RANK, alpha=64)


@torch.no_grad()
def load_model(variant):
    model, info = fresh_lora()
    if variant in ('bf16_plain', 'mlp_int8_only', 'v10_int8plus'):
        preparation = json.loads((OUT/'preparation.json').read_text())
        ffn_clips = {row['block']: row for row in preparation['ffn_calibration']}
        attention_clips = {row['layer']: row['clip'] for row in preparation['attention_clips']}
        start = time.perf_counter()
        names = [n for n, m in model.named_modules() if hasattr(m, 'lora_A') and len(m.lora_A)]
        for name in names:
            original = model.get_submodule(name)
            kind = name.rsplit('.', 1)[-1]
            folded = runtime.folded_weight(original)
            if kind in runtime.ATTENTION:
                folded = folded.to(torch.bfloat16)  # source GEPQ attention folding order
            quantized = variant == 'v10_int8plus' or (variant == 'mlp_int8_only' and kind not in runtime.ATTENTION)
            if quantized:
                if kind in runtime.ATTENTION:
                    clip = attention_clips[name]
                else:
                    clip = ffn_clips[name.rsplit('.', 1)[0]][kind.replace('_proj', '_clip')]
                q, scale = quantize(folded, clip)
                replacement = PackedLinear(q, scale, int(kind == 'down_proj'), runtime.bias_of(original), 'triton')
            else:
                replacement = torch.nn.Linear(original.in_features, original.out_features,
                                               bias=runtime.bias_of(original) is not None, device='cuda', dtype=torch.bfloat16)
                replacement.weight.copy_(folded)
                if replacement.bias is not None:
                    replacement.bias.copy_(runtime.bias_of(original))
            runtime.replace(model, name, replacement)
            original.to('cpu')
        del names, original, folded, replacement
        if variant != 'bf16_plain':
            for index, layer in enumerate(model.model.layers):
                original = layer.mlp.gate_proj
                clip = ffn_clips[f'model.layers.{index}.mlp']['gate_clip']
                q, scale = quantize(original.weight, clip)
                layer.mlp.gate_proj = PackedLinear(q, scale, 0, original.bias, 'triton')
                original.to('cpu')
            del original, q, scale
        if variant == 'v10_int8plus':
            embedding = model.get_input_embeddings()
            assert model.get_output_embeddings().weight is not embedding.weight  # Llama-3-8B is untied
            model.set_input_embeddings(PackedEmbedding(embedding))
            embedding.to('cpu')
            del embedding
        core.cleanup()
        info['setup'].append(dict(operation='materialize_fixed_deployment_format', seconds=time.perf_counter()-start,
                                  calibration='preparation.json', excludes_calibration_search=True))
    model.eval().requires_grad_(False)
    info.update(model_storage_bytes=core.module_storage(model), attention_pruning=False, ffn_pruning=False,
                activation_precision='bfloat16', calibration_applied=variant in ('mlp_int8_only', 'v10_int8plus'))
    return model, info


core.load_model = load_model


def measured(operation, function):
    core.cleanup()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    measurement = dict(operation=operation, seconds=time.perf_counter()-start, baseline_allocated_bytes=baseline,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline)
    return result, measurement


@torch.no_grad()
def preparation():
    model, info = fresh_lora()
    blocks = {f'model.layers.{i}.mlp': layer.mlp for i, layer in enumerate(model.model.layers)}
    # Same 16-guide / 2048-token cap as production, synthetic token IDs for overhead.
    generator = torch.Generator().manual_seed(25252)
    ids = torch.randint(100, 30000, (16, 128), generator=generator)
    loader = torch.utils.data.DataLoader([dict(input_ids=row, attention_mask=torch.ones_like(row)) for row in ids], batch_size=1)
    records, capture = measured('capture_original_bf16_ffn_targets_16x128',
                               lambda: runtime.collect_ffn(model, blocks, loader, torch.device('cuda'), 2048, 25252))
    result = dict(model=core.MODEL, rank=RANK, alpha=64, clipping_grid=runtime.CLIPS, synthetic_guide=True,
                  guide_samples=16, sequence=128, calibration_tokens=2048, load=info,
                  stages=[capture], ffn_calibration=[], attention_clips=[])
    path = OUT/'preparation.json'
    core.write_json(path, result)
    for name, block in blocks.items():
        _, x, y = records.pop(name)
        detail, stats = measured(name, lambda: runtime.calibrate_block(block, x.to('cuda'), y.to('cuda'), 'triton'))
        result['ffn_calibration'].append(dict(block=name, **detail, **stats))
        print('calibrated', name, detail, flush=True)
        core.write_json(path, result)
    del records, x, y
    names = [n for n, m in model.named_modules() if n.rsplit('.', 1)[-1] in runtime.ATTENTION]
    def attention():
        for name in names:
            original = model.get_submodule(name)
            packed, clip = runtime.pack_attention(original, 'triton')
            runtime.replace(model, name, packed)
            original.to('cpu')
            result['attention_clips'].append(dict(layer=name, clip=clip))
    _, stats = measured('fold_and_clip_all_qkvo_by_weight_mse', attention)
    result['stages'].append(stats)
    def embedding():
        original = model.get_input_embeddings()
        model.set_input_embeddings(PackedEmbedding(original))
        original.to('cpu')
    _, stats = measured('quantize_token_embedding', embedding)
    result['stages'].append(stats)
    result.update(deployed_model_storage_bytes=core.module_storage(model), recovery_steps=0, pruning=False,
                  total_compression_seconds=sum(r['seconds'] for r in result['stages'])+
                                            sum(r['seconds'] for r in result['ffn_calibration']))
    core.write_json(path, result)


@torch.no_grad()
def validate():
    # Full-model agreement between the real calibration path and fixed manifests.
    model, info = load_model('v10_int8plus')
    ids = torch.arange(100, 228, device='cuda').reshape(1, -1)
    output = model(input_ids=ids, use_cache=False).logits.float().cpu()
    assert torch.isfinite(output).all()
    packed_count = sum(isinstance(m, PackedLinear) for m in model.modules())
    assert packed_count == 32*7
    assert not any(hasattr(m, 'lora_A') for m in model.modules())
    assert model.model.layers[0].mlp.up_proj.out_features == 14336
    assert model.model.layers[0].self_attn.q_proj.out_features == 4096
    assert core.module_storage(model) == json.loads((OUT/'preparation.json').read_text())['deployed_model_storage_bytes']
    core.write_json(OUT/'validation.json', dict(success=True, finite_logits=True, packed_projections=packed_count,
                    all_ffn_channels_retained=True, all_attention_dimensions_retained=True,
                    recovery_steps=0, model_storage_bytes=core.module_storage(model), nlg_rank=RANK))


def run_variant(variant):
    model, info = load_model(variant)
    result = dict(variant=variant, model=core.MODEL, dtype='bfloat16', attention_backend='sdpa',
                  info=info, inference=[], decode=[], training=[], instrumented=[])
    path = OUT/f'{variant}_summary.json'
    core.write_json(path, result)
    for b, s in core.SHAPES:
        print(variant, 'inference', b, s, flush=True)
        result['inference'].append(core.inference(model, b, s))
        core.write_json(path, result)
    for s in (128, 512):
        print(variant, 'decode', s, flush=True)
        result['decode'].append(core.decode(model, s))
        core.write_json(path, result)
    for s in (128, 512):
        print(variant, 'module_profile_inference', s, flush=True)
        result['instrumented'].append(core.instrument(model, variant, s, 'inference'))
        core.write_json(path, result)
    # v10 has no training/recovery after compression: only actual pre-compression
    # BF16 LoRA fit and BF16 full-tuning reference are valid training workloads.
    scopes = ['full_backward', 'full_adamw'] if variant == 'bf16_plain' else ['lora_all'] if variant == 'bf16_lora' else []
    for scope in scopes:
        for b, s in ((1, 128), (1, 512), (4, 128)):
            print(variant, 'training', scope, b, s, flush=True)
            result['training'].append(core.training(model, b, s, scope))
            core.write_json(path, result)
        result['instrumented'].append(core.instrument(model, variant, 128, scope))
        core.write_json(path, result)
    core.kernel_profile(model, variant, 'inference')
    if variant in ('bf16_plain', 'bf16_lora'):
        core.kernel_profile(model, variant, 'full_backward' if variant == 'bf16_plain' else 'lora_all')
    result['host_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    core.write_json(path, result)


def source_snapshot():
    files = ['stripv10_packed.py', 'stripv10_triton.py', 'stripv10_runtime.py', 'stripv10_generation.py',
             'fisher_runtime.py', 'models/lora_layer.py', 'stripv8_runtime.py', 'stripv8_packed.py',
             'run_generation.py', 'strip_generation_common.py', 'ver10.sh']
    files += [str(p.relative_to(ROOT)) for p in OUT.glob('*.py')]
    hashes = {}
    for relative in files:
        source = ROOT/relative
        dest = OUT/'source_snapshot'/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        hashes[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    core.write_json(OUT/'measurement_source_sha256.json', hashes)


def driver():
    source_snapshot()
    env = dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
               triton=triton.__version__, cuda=torch.version.cuda, platform=platform.platform(),
               gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), model=core.MODEL, seed=25252,
               shapes=core.SHAPES, variants=VARIANTS, rank=RANK, alpha=64, gpu_index=1,
               timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'),
               nvidia_smi=subprocess.check_output(['nvidia-smi'], text=True),
               note='Synthetic prompts, pretrained weights, fresh zero-B LoRA; overhead only, no accuracy claim')
    core.write_json(OUT/'environment.json', env)
    statuses = []
    for variant in ['preparation', *VARIANTS, 'validation']:
        print('START', variant, flush=True)
        start = time.perf_counter()
        with (OUT/f'{variant}_run.log').open('w') as stream:
            process = subprocess.run([sys.executable, __file__, '--variant', variant], cwd=ROOT,
                                     stdout=stream, stderr=subprocess.STDOUT)
        statuses.append(dict(variant=variant, returncode=process.returncode, seconds=time.perf_counter()-start))
        core.write_json(OUT/'run_status.json', statuses)
        print('DONE', statuses[-1], flush=True)
        if process.returncode:
            raise RuntimeError((OUT/f'{variant}_run.log').read_text()[-6000:])
    subprocess.run([sys.executable, str(OUT/'process_traces.py')], check=True)
    subprocess.run([sys.executable, str(OUT/'make_report.py')], check=True)
    core.write_json(OUT/'complete.json', dict(success=True, variants=VARIANTS, report='overhead_report.md'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=[*VARIANTS, 'preparation', 'validation'])
    args = parser.parse_args()
    torch.manual_seed(25252)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    if args.variant == 'preparation':
        preparation()
    elif args.variant == 'validation':
        validate()
    elif args.variant:
        run_variant(args.variant)
    else:
        driver()
