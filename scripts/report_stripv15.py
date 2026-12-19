"""Update the readable V15 reasoning table from saved per-target metrics."""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
TASKS=('arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande')
TARGETS=(.2,.3,.4,.5)
TASK_LABELS=('ARC-C','ARC-E','BoolQ','HellaSwag','OBQA','PIQA','SIQA','Winogrande')


def tag(value):return 'save_'+format(value,'.6g').replace('.','p')


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


def compression_status(path,total_layers=36):
    try:
        with path.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-65536))
            lines=f.read().decode('utf-8',errors='replace').splitlines()
    except OSError:
        return 'Queued'
    for line in reversed(lines):
        if '"event": "capture_layer"' in line:
            match=re.search(r'"layer": (\d+)',line)
            if match:return f'Compressing layer {int(match.group(1))+1}/{total_layers}'
        if '"event": "commit_layer"' in line:
            match=re.search(r'"layer": (\d+)',line)
            if match:return f'Completed layer {int(match.group(1))+1}/{total_layers}'
        if '"event": "capture_allocation_guide"' in line:
            return 'Capturing calibration features'
    return 'Preparing student'


def update(run,model='Qwen3-4B'):
    destination=ROOT/'docs/reports'/f'stripv15_{model.lower().replace("-","_")}_{run}.md'
    header=['Target saving','Actual saving','Model GiB','MLP INT2 channels','Quality check',*TASK_LABELS,'Macro average']
    lines=['# STRIPv15 Qwen3-4B reasoning results','',
           f'- Run ID: `{run}`',
           '- Method: selected MLP channels use INT2; Attention and all other weights remain BF16.',
           '- Savings are measured against whole-model registered tensor bytes. INT2 retains the weights in quantized form.',
           '- Task values are zero-shot answer-continuation accuracy (%) on official evaluation splits. HellaSwag uses its native acc_norm.',
           '- `—` means no completed result is available; it does not mean 0%.','',
           '| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']
    for target in TARGETS:
        path=ROOT/'outputs/stripv15'/model/tag(target)/run/'metrics.json'
        data=read(path)
        if data is None:
            stage=compression_status(ROOT/'logs/stripv15'/model/tag(target)/run/'experiment.log')
            row=[f'{target:.0%}','—','—','—',stage,*(['—']*len(TASKS)),'—']
        else:
            budget=data['budget'];layers=budget['layers'];scores=data.get('datasets',{})
            fraction=(sum(r['int2_channels'] for r in layers)/sum(r['original_channels'] for r in layers)) if layers else 0
            values=[scores.get(task,{}).get('accuracy') for task in TASKS]
            task_cells=[f'{100*v:.2f}' if v is not None else '—' for v in values]
            macro=f'{100*sum(v for v in values if v is not None)/len(TASKS):.2f}' if all(v is not None for v in values) else '—'
            status='Passed' if data.get('quality_accepted') else 'Failed'
            if not data.get('evaluation_complete'):status+='; evaluating'
            row=[f'{target:.0%}',f"{budget['actual_savings']:.3%}",
                 f"{budget['after']['total_bytes']/2**30:.3f}",f'{fraction:.2%}',status,*task_cells,macro]
        lines.append('| '+' | '.join(row)+' |')
    lines+=['','The quality check uses an MLP output-error threshold on calibration data; it is separate from official task accuracy.',
            f'Updated: {datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")} (Asia/Taipei).','']
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.tmp');temporary.write_text('\n'.join(lines));temporary.replace(destination)
    return destination


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',default='Qwen3-4B')
    args=p.parse_args();print(update(args.run,args.model))
