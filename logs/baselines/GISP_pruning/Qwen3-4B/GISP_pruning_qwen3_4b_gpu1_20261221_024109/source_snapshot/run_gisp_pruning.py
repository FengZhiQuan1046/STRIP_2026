"""Original GISP pruning trajectory on Qwen3 with live reasoning results."""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from methods.gisp_pruning.runtime import Trajectory, SOURCE
from methods.stripv14.gisp_data import NATIVE, build_records, save_artifact
from methods.stripv14.gisp_obqa import SOURCE as DATA_SOURCE
from methods.stripv14.evaluation import Loader, evaluate
from methods.stripv11.stripv11_layers import tensor_bytes
from run_gisp_2bit import write

ROOT = Path(__file__).resolve().parent


def save_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='GISP_pruning_qwen3_4b_gpu1_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--tokens', type=int, default=512000)
    parser.add_argument('--iterations', type=int, default=112)
    parser.add_argument('--ratio', type=float, default=.7)
    parser.add_argument('--eval-batch', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.tokens < 7 or args.iterations < 2 or not 0 < args.ratio < 1:
        parser.error('Invalid calibration budget or iterative schedule')
    os.chdir(ROOT)
    set_seed(0)
    torch.set_num_threads(4)
    log = Path('logs/baselines/GISP_pruning/Qwen3-4B') / args.run
    out = Path('outputs/baselines/GISP_pruning/Qwen3-4B') / args.run
    artifacts = Path('npz_artifacts/GISP_pruning/Qwen3-4B') / args.run
    log.mkdir(parents=True, exist_ok=args.resume)
    artifacts.mkdir(parents=True, exist_ok=args.resume)
    report = Path('docs/reports') / (args.run + '.md')
    sources = [Path(__file__), Path('methods/gisp_pruning/runtime.py'), Path('methods/gisp_2bit/runtime.py'),
               Path('run_gisp_2bit.py'), Path('methods/stripv14/gisp_data.py'), Path('methods/stripv14/gisp_obqa.py'),
               Path('methods/stripv14/evaluation.py'), DATA_SOURCE, SOURCE,
               SOURCE.parent / 'non_uniform_pruner.py',
               SOURCE.parent.parent / 'script/GISP/cmqa/GISPv2_0_llama2_7b_cmqa_ori.yml']
    fingerprints = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    snapshot = log / ('recovery_' + datetime.now().strftime('%Y%m%d_%H%M%S') if args.resume else 'source_snapshot')
    for path in sources:
        resolved = path.resolve()
        relative = resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else Path('external_GISP') / resolved.relative_to(SOURCE.parents[3])
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    state = dict(name='GISP_pruning', model='Qwen/Qwen3-4B', physical_gpu=1, run=args.run,
                 status='preparing', config=vars(args), results={}, source_sha256=fingerprints,
                 protocol='Original GISP first-order global Attention+MLP pruning, native seven-task CMQA calibration, 512000-token budget, 112-step linear schedule toward 0.7, seed 0, skip first 10% and last decoder layer, no rollback or fine-tuning',
                 adaptations=[
                     'Execute upstream obtain_info_iterative and prune_oneshot directly from the local GISP source.',
                     'Use native Qwen3 SDPA forward, head_dim and q/k norms; upstream Qwen2 forward is incompatible.',
                     'Original GQA masking zeros Q rows and O columns; shared K/V parameters remain unchanged. Native Qwen3 gives equivalent active-head outputs without replacing attention forward.',
                     'Reuse the audited Qwen3 calibration adapter: one-sequence gradient microbatches with exact native batch token weights. BF16 accumulation order can differ from upstream dynamic batches.',
                     'Retain audited BoolQ cache alias and Winogrande string-label normalization.',
                     'Evaluate the upstream dense zero-mask representation. No low-bit conversion, no scale fitting, and no physical matrix shrinking.',
                     'Evaluate the original seven CMQA tasks plus SIQA; SIQA is evaluation-only.',
                     'Stop this trajectory after all four measured decoder-sparsity thresholds are evaluated; later schedule steps are not needed for the requested baseline.',
                 ])
    if args.resume:
        previous = json.loads((log / 'status.json').read_text())
        expected = {key: value for key, value in vars(args).items() if key != 'resume'}
        actual = {key: value for key, value in previous['config'].items() if key != 'resume'}
        if actual != expected or previous['source_sha256'] != fingerprints:
            raise ValueError('Resume configuration or sources changed')
        state = previous
        state.pop('error', None)

    def persist():
        write(log / 'status.json', state)
        lines = ['# GISP pruning reproduction: Qwen3-4B', '', f"Status: {state['status']}", '',
                 'GPU1. Original zero-masking pruning; all stored tensors retain native BF16/FP32 precision.', '',
                 f"Latest progress: {json.dumps(state.get('progress', {}))}", '',
                 '| Decoder sparsity threshold | Measured decoder sparsity | Selected whole-model weight fraction | Task | Accuracy | Accuracy normalized |',
                 '| --- | --- | --- | --- | --- | --- |']
        for target, result in state['results'].items():
            for task, score in result['datasets'].items():
                lines.append(f"| {target} | {result['upstream_decoder_sparsity']:.6f} | {result['selected_whole_model_weight_fraction']:.6f} | {task} | {score.get('acc', '')} | {score.get('acc_norm', '')} |")
        if not state['results']:
            lines.append('| Pending | | | | | |')
        lines.extend(['', '## Protocol', '', state['protocol'], '',
                      'Evaluation thresholds 0.2/0.3/0.4/0.5 follow upstream `check_sparsity(real_pruning=False)`: one minus nonzero decoder linear weights divided by all decoder parameters. Embeddings and LM head are excluded from that denominator. Dense BF16 storage is unchanged by zero masking; this is not a byte-saving measurement.', '',
                      'Each threshold evaluates all eight tasks on one shared CMQA-calibrated model. There are no dataset-specific calibration/transfer sweeps. Complete per-task evaluations are written immediately; pending cells are not results.', '',
                      '## Compatibility and execution details', '', *['- ' + item for item in state['adaptations']], '',
                      'Masks, per-step scores, calibration data, model configuration and source snapshots are retained. The original pretrained checkpoint plus a saved mask exactly reconstructs the pruned model; weights are never trained. Use `--resume` with unchanged sources/settings to recover the latest committed step.', ''])
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text('\n'.join(lines))

    def emit(**event):
        event['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
        print(json.dumps(event, allow_nan=False), flush=True)
        with (log / 'progress.jsonl').open('a') as handle:
            handle.write(json.dumps(event, allow_nan=False) + '\n')
        state['progress'] = event
        persist()

    persist()
    try:
        tokenizer = AutoTokenizer.from_pretrained(state['model'], cache_dir='/workspace/P78123011/cache', local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        records, manifest = [], {}
        for task in NATIVE:
            emit(event='prepare_calibration', task=task)
            data, validation, groups, info = build_records(task, tokenizer, args.tokens // 7, 0)
            info['artifact'] = save_artifact(artifacts, task, data, groups, validation)
            manifest[task] = info
            records.extend(data)
        manifest_path = log / 'data_manifest.json'
        if args.resume and manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Resume calibration manifest changed')
        write(manifest_path, manifest)
        emit(event='load_original_backbone', calibration_options=len(records))
        model = AutoModelForCausalLM.from_pretrained(state['model'], cache_dir='/workspace/P78123011/cache', local_files_only=True,
                                                   torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
        model.config.use_cache = False
        write(log / 'original_model_config.json', model.config.to_dict())
        initial_bytes = tensor_bytes(model)
        state['model_revision'] = getattr(model.config, '_commit_hash', None)
        trajectory = Trajectory(model, records, emit)
        targets = [.2, .3, .4, .5]
        start_step = 0
        checkpoint = artifacts / 'trajectory_latest.pt'
        if args.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if saved['source_sha256'] != fingerprints:
                raise ValueError('Checkpoint source fingerprints changed')
            trajectory.masks = saved['masks']
            trajectory.apply()
            start_step = saved['step'] + 1
            emit(event='restored_zero_masks', completed_step=saved['step'])

        def evaluate_due(sparsity, step):
            for target in targets:
                current = state['results'].get(str(target))
                if current and current.get('complete'):
                    continue
                if sparsity['upstream_decoder_sparsity'] < target:
                    continue
                if current is None:
                    current = dict(**sparsity, step=step, datasets={}, dense_registered_bytes=tensor_bytes(model),
                                   registered_storage_saving=1 - tensor_bytes(model) / initial_bytes)
                    state['results'][str(target)] = current
                    save_atomic(artifacts / f'mask_{target:g}.pt', dict(step=step, masks=trajectory.masks,
                                sparsity=sparsity, source_sha256=fingerprints, model_config=model.config.to_dict()))
                if current['step'] != step:
                    raise ValueError('Unfinished evaluation does not match the restored trajectory step')
                state['status'] = f'evaluating_{target:g}'
                model.requires_grad_(False)
                for task in [*NATIVE, 'siqa']:
                    if task in current['datasets']:
                        continue
                    emit(event='evaluate_task', target=target, task=task)
                    loader = Loader(task, tokenizer, batch=args.eval_batch)
                    loader.collect_resources = False
                    with torch.no_grad():
                        score, _ = evaluate(model, loader, 'cuda')
                    current['datasets'][task] = score
                    destination = out / f'pruned_{target:g}' / task
                    write(destination / 'metrics.json', score)
                    with (destination / 'predictions.jsonl').open('w') as handle:
                        for prediction in loader.last_predictions:
                            handle.write(json.dumps(prediction) + '\n')
                    emit(event='task_complete', target=target, task=task, acc=score.get('acc'), acc_norm=score.get('acc_norm'))
                current['complete'] = True
                persist()

        if start_step:
            evaluate_due(trajectory.sparsity(), start_step - 1)
        schedule = torch.linspace(0, args.ratio, args.iterations, device='cuda')
        for step in range(start_step, args.iterations):
            if all(state['results'].get(str(target), {}).get('complete') for target in targets):
                break
            ratio = schedule[step]
            state.update(status='calibrating', step=step, structural_ratio=float(ratio))
            emit(event='iteration_start', step=step, structural_ratio=float(ratio))
            scores = trajectory.scores()
            trajectory.prune(scores, ratio)
            sparsity = trajectory.sparsity()
            save_atomic(checkpoint, dict(step=step, masks=trajectory.masks, scores=scores,
                        sparsity=sparsity, source_sha256=fingerprints, model_config=model.config.to_dict()))
            with (log / 'trajectory.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(step=step, structural_ratio=float(ratio), **sparsity)) + '\n')
            emit(event='iteration_complete', step=step, **sparsity)
            evaluate_due(sparsity, step)
        if not all(state['results'].get(str(target), {}).get('complete') for target in targets):
            raise RuntimeError('Schedule did not reach every evaluation sparsity threshold')
        state['status'] = 'complete'
        emit(event='complete')
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        persist()
        raise


if __name__ == '__main__':
    main()
