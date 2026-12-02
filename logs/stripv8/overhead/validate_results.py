"""Verify coverage, timing samples, FLOPs conservation and report artifacts."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
variants = ['bf16_plain', 'bf16_lora', 'bf16_matched_adapter', 'v8', 'mlp_fp8_all']
checks = []
for variant in variants:
    data = json.loads((HERE / f'{variant}_summary.json').read_text())
    assert len(data['inference']) == 4 and len(data['decode']) == 2
    expected_training = 6 if variant in ('bf16_plain', 'bf16_lora') else 3
    assert len(data['training']) == expected_training
    for case in data['inference']:
        assert case['peak_allocated_bytes'] >= data['info']['model_storage_bytes']
        samples = case['gpu_ms']['samples']
        assert len(samples) == 12
        assert all(value > 0 and math.isfinite(value) for value in samples)
    for profile in data['instrumented']:
        grouped = sum(group['forward_matmul_attention_flops'] for group in profile['groups'])
        stem = f"{variant}_s{profile['sequence']}_{profile['scope']}"
        with (HERE / f'{stem}_modules.csv').open() as stream:
            module_records = list(csv.DictReader(stream))
        rope_flops = sum(int(row['corrected_forward_matmul_attention_flops']) for row in module_records
                         if row['name'] == 'model.rotary_emb')
        assert grouped + rope_flops == profile['forward_matmul_attention_flops'], (variant, profile['scope'])
    for case in data['training']:
        assert len(case['samples']) == 5
        assert all(math.isfinite(sample['loss']) for sample in case['samples'])
        assert case['trainable_values'] > 0
    checks.append(dict(variant=variant, forward_cases=4, decode_cases=2,
                       training_cases=len(data['training']),
                       module_profiles=len(data['instrumented']), checks='passed'))
with (HERE / 'module_metrics.csv').open() as stream:
    rows = list(csv.DictReader(stream))
expected_module_rows = 0
for variant in variants:
    for path in HERE.glob(f'{variant}_s*_modules.csv'):
        with path.open() as stream:
            expected_module_rows += sum(1 for row in csv.DictReader(stream))
assert len(rows) == expected_module_rows and len(rows) > 10000
traces = json.loads((HERE / 'trace_validation.json').read_text())
assert len(traces) == 9
hashes = json.loads((HERE / 'source_sha256.json').read_text())
for name, expected in hashes.items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
report = (HERE / 'overhead_report.md').read_text()
assert report.count('```') % 2 == 0
assert '### Packed kernel' in report and '### Recovery 模組' in report
statuses = json.loads((HERE / 'run_status.json').read_text())
assert all(row['returncode'] == 0 for row in statuses)
result = dict(success=True, variant_checks=checks, module_rows=len(rows), traces=len(traces),
              source_files=len(hashes), flops_group_plus_rope_conservation=True,
              report_fences_paired=True, raw_timing_sample_counts_passed=True,
              source_hashes_verified=True)
(HERE / 'validation.json').write_text(json.dumps(result, indent=2))
(HERE / 'complete.json').write_text(json.dumps(dict(success=True, variants=len(variants),
    process_status_records=len(statuses), validation='validation.json', report='overhead_report.md'), indent=2))
print(json.dumps(result, indent=2))
