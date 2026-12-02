"""GPU1 ver9 overhead suite, reusing the audited v8 measurement routines."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import torch
import transformers
import triton

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
CORE_PATH = ROOT / 'logs/stripv8/overhead/benchmark.py'
spec = importlib.util.spec_from_file_location('overhead_core', CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.OUT = OUT
core.ROOT = ROOT

import stripv9_runtime
from stripv9_packed import PackedLinear as SharedLinear
from stripv8_packed import PackedLinear as FP8Linear, PackedLoRA, quantize as fp8_quantize

VARIANTS = ['bf16_plain', 'bf16_lora', 'bf16_matched_adapter', 'mlp_fp8_all', 'v9_quantized']
ORIGINAL_LOAD_MODEL = core.load_model


def load_model(variant):
    if variant != 'v9_quantized':
        return ORIGINAL_LOAD_MODEL(variant)
    model, info = ORIGINAL_LOAD_MODEL('bf16_lora')
    generator = torch.Generator().manual_seed(25252)
    start = time.perf_counter()
    for block in model.model.layers:
        for kind, axis in (('up_proj', 0), ('down_proj', 1), ('gate_proj', 0)):
            original = getattr(block.mlp, kind)
            source = original if kind == 'gate_proj' else original.base_layer
            packed = SharedLinear(source, axis, clip=1., backend='triton')
            replacement = packed if kind == 'gate_proj' else PackedLoRA(packed, original, 0, generator)
            setattr(block.mlp, kind, replacement)
    del original, source, packed, replacement
    core.cleanup()
    info['setup'].append(dict(operation='all_layers_shared_exponent_quantize_pack',
                              seconds=time.perf_counter()-start, clipping=1., calibrated=False))
    info['model_storage_bytes'] = core.module_storage(model)
    info['format'] = 'shared_e4_s1m5_pair'
    info['workflow'] = 'direct quantized runtime; standard ver9 runner remains BF16 fit-only'
    return model, info


core.load_model = load_model


def fp8_linear(original, axis, clip=1., backend='reference'):
    values, scale = fp8_quantize(original.weight, clip)
    return FP8Linear(values, scale, axis, original.bias, backend)


def preparation():
    torch.manual_seed(25252)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = ORIGINAL_LOAD_MODEL('bf16_lora')
    block = model.model.layers[0].mlp
    results = []
    options = argparse.Namespace(seed=25252, stripv9_no_joint_clipping=False, stripv9_recovery_rank=0)
    for tokens in (128, 512, 2048):
        inputs = torch.randn(tokens, 4096, device='cuda', dtype=torch.bfloat16)
        with torch.no_grad():
            targets = block(inputs)
        host_inputs, host_targets = inputs.cpu(), targets.cpu()
        for label, constructor in (('fp8_all_three', fp8_linear), ('shared_all_three', SharedLinear)):
            print('calibration', label, tokens, flush=True)
            record = {'layer0': (torch.arange(tokens), host_inputs, host_targets)}
            core.cleanup()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with patch.object(stripv9_runtime, 'PackedLinear', constructor):
                packed, details = stripv9_runtime.calibrate_ffn({'layer0': block}, record, options, 'triton')
            torch.cuda.synchronize()
            results.append(dict(operation='joint_gate_up_down_125_candidates', variant=label, tokens=tokens,
                                seconds=time.perf_counter()-start,
                                baseline_allocated_bytes=baseline,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                                details=details))
            del packed, record
            core.cleanup()
            core.write_json(OUT/'preparation.json', results)
        del inputs, targets, host_inputs, host_targets
        core.cleanup()


def source_snapshot():
    files = [CORE_PATH, ROOT/'stripv9_packed.py', ROOT/'stripv9_triton.py', ROOT/'stripv9_runtime.py',
             ROOT/'stripv9_generation.py', ROOT/'stripv8_packed.py', ROOT/'stripv8_triton.py',
             ROOT/'stripv8_runtime.py', ROOT/'fisher_runtime.py', ROOT/'models/lora_layer.py',
             ROOT/'run_reasoning.py', ROOT/'strip_generation_common.py', OUT/'benchmark.py']
    hashes = {}
    for source in files:
        relative = source.relative_to(ROOT)
        destination = OUT/'source_snapshot'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    core.write_json(OUT/'measurement_source_sha256.json', hashes)


def driver():
    torch.cuda.set_device(0)
    source_snapshot()
    environment = dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
                       triton=triton.__version__, cuda=torch.version.cuda, platform=platform.platform(),
                       gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                       device_properties=str(torch.cuda.get_device_properties(0)),
                       cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       model=core.MODEL, cache=core.CACHE, seed=25252, shapes=core.SHAPES,
                       timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'), variants=VARIANTS,
                       nvidia_smi=subprocess.check_output(['nvidia-smi'], text=True),
                       git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                       interpretation=dict(standard_ver9='bf16_lora: fit-only; no automatic compression',
                                           quantized_ver9='v9_quantized: direct shared-exponent FFN runtime',
                                           attention='original full projections in every variant'))
    core.write_json(OUT/'environment.json', environment)
    statuses = []
    for variant in [*VARIANTS, 'preparation']:
        print('START', variant, flush=True)
        start = time.perf_counter()
        with (OUT/f'{variant}_run.log').open('w') as stream:
            result = subprocess.run([sys.executable, __file__, '--variant', variant], cwd=ROOT,
                                    stdout=stream, stderr=subprocess.STDOUT)
        statuses.append(dict(variant=variant, returncode=result.returncode, seconds=time.perf_counter()-start))
        core.write_json(OUT/'run_status.json', statuses)
        print('DONE', statuses[-1], flush=True)
        if result.returncode:
            print((OUT/f'{variant}_run.log').read_text()[-6000:], flush=True)
    core.write_json(OUT/'measurement_complete.json', dict(success=all(row['returncode']==0 for row in statuses)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=[*VARIANTS, 'preparation'])
    args = parser.parse_args()
    if args.variant == 'preparation':
        preparation()
    elif args.variant:
        core.run_variant(args.variant)
    else:
        driver()
