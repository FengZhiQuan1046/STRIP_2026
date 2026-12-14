"""Run the repaired soft-prompt suite on GPU1, with a persistent English batch report."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = args.output.resolve()
root.mkdir(parents=True, exist_ok=True)
models = [('4B', 8, 8, 1), ('8B', 2, 2, 4), ('14B', 1, 1, 8)]
# Prioritize the reported regression for all three checkpoints.
jobs = [(model, 'reasoning', 'arce', train, evaluate, accumulation) for model, train, evaluate, accumulation in models]
for model, train, evaluate, accumulation in models:
    jobs += [(model, 'reasoning', task, train, evaluate, accumulation)
             for task in ('arcc','boolq','hellaswag','obqa','piqa','siqa','winogrande')]
    jobs += [(model, 'generation', task, 1, evaluate, 8)
             for task in ('natural_question','gsm8k','mbpp')]

state = dict(status='running', physical_gpu=1, prompt_learning_rate=.001, head_learning_rate=.0001,
             trainable_dtype='float32', checkpoint_selection='final_training_step',
             requested_model_labels=['4B','8B','13B'], actual_models=['Qwen/Qwen3-4B','Qwen/Qwen3-8B','Qwen/Qwen3-14B'],
             cases=[])
if (root/'status.json').exists():
    state = json.loads((root/'status.json').read_text())
    state['status'] = 'running'
    for row in state['cases']:
        if row['status'] == 'running':
            row['status'] = 'interrupted; restarted without checkpoint saving'
def now():
    return dt.datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')

def save():
    (root/'status.json').write_text(json.dumps(state, indent=2)+'\n')
    lines = ['# STRIPv6 Prompt: three-model rerun', '', f'Batch status: **{state["status"]}**.', '',
        'Device: physical GPU1. All jobs run sequentially in one tmux session. ARC-Easy is run first for all three models.', '',
        'The requested 13B label maps to **Qwen3-14B**, matching earlier experiments. The actual checkpoint is always labeled 14B.', '',
        'Repair: prompt LR 0.001, classifier LR 0.0001, FP32 trainable parameters and optimizer states, gradient norm limit 1.0, '
        'final trained prompt used directly in memory; no checkpoint files are saved. The backbone stays BF16 and has no LoRA. Gradient checkpointing is enabled. '
        'Pruning policy, all 19 candidate retentions and both output figures are retained.', '',
        'The original dataset files, input format, fit/guide/search/verification split, model checkpoints, and pruning policy are retained. '
        'No additional data split or checkpoint selection is applied.', '',
        '| Model | Suite | Dataset | Status | Baseline / final full-split score | Artifacts |',
        '|---|---|---|---|---|---|']
    for row in state['cases']:
        score = '—'
        if 'baseline' in row:
            score = f"{row['baseline']:.4%} / {row['final']:.4%}"
        link = f"[console]({row['console']})"
        if row.get('report'):
            link += f"; [task report]({row['report']})"
        lines.append(f"| {row['model']} | {row['suite']} | {row['task']} | {row['status']} | {score} | {link} |")
    lines += ['', 'Each task report links the complete evaluation curve and projection mix. Each curve point evaluates every row of '
              'the complete labeled source split. The task directory preserves all trials, scores, final predictions, CSV and JSON. '
              'The batch continues to the next dataset if one task fails; failed tasks are explicitly marked. No score is inferred.', '']
    report = ROOT / 'outputs/stripv6_prompt/summaries' / f'{root.name}.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('\n'.join(lines))

save()
for number, (model, suite, task, train_batch, eval_batch, accumulation) in enumerate(jobs, 1):
    if any(row['model'] == f'Qwen3-{model}' and row['suite'] == suite and row['task'] == task
           and row['status'] == 'complete' for row in state['cases']):
        continue
    version = f'stripv6_prompt_qwen3_{model.lower()}_{root.name}'
    console = root / f'{number:02d}_Qwen3-{model}_{task}.log'
    row = dict(model=f'Qwen3-{model}', suite=suite, task=task, status='running', started=now(), console=str(console))
    state['cases'].append(row)
    save()
    env = os.environ.copy()
    env.update(GPU_ID='1', CUDA_VISIBLE_DEVICES='1', MODEL_NAME_OR_PATH=f'Qwen/Qwen3-{model}',
               VERSION=version, TASKS=task, PROMPT_LEARNING_RATE='0.001',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    command = ['bash', f'cmd/stripv6_prompt_{suite}/qwen3_4b.sh',
               '--per_device_train_batch_size', str(train_batch), '--per_device_eval_batch_size', str(eval_batch),
               '--gradient_accumulation_steps', str(accumulation), '--prompt_head_learning_rate', '.0001',
               '--prompt_max_grad_norm', '1', '--prompt_gradient_checkpointing']
    row['command'] = command
    print(f'{now()} START {number}/{len(jobs)} Qwen3-{model} {suite} {task}', flush=True)
    with console.open('w') as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    row.update(status='complete' if result.returncode == 0 else 'failed', exit_code=result.returncode, finished=now())
    base = ROOT / 'outputs/stripv6_prompt'
    paths = list(base.glob(f'**/{version}_*/stripv6_metrics.json'))
    # Filter by task, since the version identifies the batch/model rather than only this job.
    paths = [p for p in paths if task in p.parts]
    if result.returncode == 0 and paths:
        metrics = json.loads(max(paths, key=lambda p: p.stat().st_mtime).read_text())
        folder = max(paths, key=lambda p: p.stat().st_mtime).parent
        row.update(baseline=metrics['baseline']['accuracy'], final=metrics['selected']['accuracy'],
                   report=str(folder/'report.md'), samples=metrics['baseline']['samples'])
    elif result.returncode == 0:
        row.update(status='failed', artifact_error='Process succeeded but expected complete metric artifacts were missing')
    save()
    print(f'{now()} {row["status"].upper()} Qwen3-{model} {task}', flush=True)
state.update(status='complete' if all(any(row['model'] == f'Qwen3-{m}' and row['suite'] == suite and row['task'] == task and row['status'] == 'complete' for row in state['cases']) for m, suite, task, *_ in jobs) else 'finished_with_failures', finished=now())
save()
sys.exit(0 if state['status']=='complete' else 1)
