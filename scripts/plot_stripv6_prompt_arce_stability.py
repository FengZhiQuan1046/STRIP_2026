"""Compare old ARC-Easy fitting collapse with repaired full-split fitting diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--batch', type=Path, required=True)
args = parser.parse_args()
args.batch.mkdir(parents=True, exist_ok=True)
old = ROOT/'logs/stripv6_prompt/arce/stripv6_prompt_qwen3_4b_reasoning_20261212_213400_1441042/logging_stripv6_prompt.log'

def rows(path):
    result=[]
    if not path.exists():return result
    for line in path.read_text().splitlines():
        if '{' not in line:continue
        try:result.append(json.loads(line[line.index('{'):]))
        except ValueError:pass
    return result

old_rows = rows(old)
series = [('Old 4B: shared LR 0.01, BF16', [r for r in old_rows if r.get('phase')=='fit'], 'tab:red')]
for model,color in [('4B','tab:blue'),('8B','tab:orange'),('14B','tab:green')]:
    candidates=list((ROOT/'logs/stripv6_prompt'/f'Qwen--Qwen3-{model}'/'arce').glob('*stable_v2*/logging_stripv6_prompt.log'))
    if candidates:
        path=max(candidates, key=lambda p:p.stat().st_mtime)
        data=[r for r in rows(path) if r.get('phase')=='fit']
        if data:series.append((f'Repaired {model}: separate LRs, FP32',data,color))

fig, ax=plt.subplots(figsize=(12,7.7))
fig.subplots_adjust(left=.09,right=.98,top=.91,bottom=.38)
raw=[]
for label,data,color in series:
    ax.plot([r['step'] for r in data], [100*r['accuracy'] for r in data], 'o-', label=label,color=color)
    raw += [dict(series=label,step=r['step'],full_split_accuracy=r['accuracy'],samples=r['samples']) for r in data]
ax.axhline(25,color='gray',linestyle=':',label='25%: four-choice chance reference (approximate)')
ax.set(xlabel='Completed optimizer updates during fitting',ylabel='Complete ARC-Easy test accuracy (%)',
       title='ARC-Easy: training stability before pruning',ylim=(0,100))
ax.grid(alpha=.2)
ax.legend(fontsize=9)
notes=[
    'Each colored point evaluates all 2,376 labeled ARC-Easy test examples before any pruning.',
    'X = optimizer update count; Y = classification accuracy in percent. Lines connect checkpoints within a run.',
    'Red = old 4B run; other colors = repaired runs if fitting evaluations have already been recorded.',
    'Gray dotted 25% is an approximate four-choice reference; rare questions have a different number of choices.',
    'These test curves are diagnostics. The repaired checkpoint is selected only by separate training-only validation loss.',
    'Optimizer settings, precision, clipping and checkpoint selection changed together; this is not an isolated attribution ablation.'
]
import textwrap
text='\n'.join('\n'.join(textwrap.wrap('- '+note, width=125, subsequent_indent='  ')) for note in notes)
fig.text(.05,.32,text,va='top',ha='left',fontsize=10,linespacing=1.5)
fig.savefig(args.batch/'arce_training_stability.png',dpi=170)
plt.close(fig)
with (args.batch/'arce_training_stability.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=['series','step','full_split_accuracy','samples'])
    writer.writeheader();writer.writerows(raw)
(args.batch/'old_arce_evaluations.json').write_text(json.dumps([r for r in old_rows if r.get('type')=='evaluation'],indent=2)+'\n')
(args.batch/'diagnosis.md').write_text('''# ARC-Easy training collapse and repair

The original Qwen3-4B run reached **77.78%** complete-test accuracy at fitting step 200, fell to **26.35%** at step 300, and ended fitting at **25.51%**. The pre-pruning baseline was already **25.51%**, whereas final pruning accuracy was **25.13%**. Thus the major loss occurred during adaptation before pruning.

Code inspection found that the original optimizer updated both the soft prompt and the randomly initialized classification head at learning rate **0.01**, with BF16 trainable parameters and AdamW moments, without gradient norm clipping. The training schedule selected the final weights rather than a checkpoint validated on training-only data. The timing is consistent with unstable optimization near the end of warmup. These observations identify concrete stability problems; they do not isolate how much each contributes without controlled ablations.

The repaired run uses prompt LR **0.001**, classifier LR **0.0001**, FP32 trainable parameters and AdamW states, and gradient norm clipping at **1.0**. The transformer remains frozen in BF16, and there are no LoRA parameters. A held-out portion of the fit training data selects the minimum validation-loss adaptation checkpoint. That checkpoint is restored before pruning. Test accuracy never selects the checkpoint. Gradient checkpointing controls memory for the larger models.

![Complete-test fitting diagnostics](arce_training_stability.png)

Raw data: [curve table](arce_training_stability.csv), [original evaluation records](old_arce_evaluations.json). The figure reflects available logged evaluations when generated and does not imply pending jobs are complete. Optimizer-update counts are not exactly equivalent training-example exposures if effective batch sizes differ from historical runs.

The rerun processes ARC-Easy first for Qwen3-4B, 8B and 14B, followed by the remaining reasoning and NLG tasks. The historical requested 13B label maps to the actual **Qwen3-14B** checkpoint. The existing v6 pruning policy and complete-split plotting contract are retained. See the [batch report](report.md) for live task status.
''')
