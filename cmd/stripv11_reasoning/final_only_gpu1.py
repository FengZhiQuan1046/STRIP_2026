"""Resume only incomplete model/task/ratio combinations; one full final evaluation."""
import json,os,subprocess,time,argparse,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()
parser=argparse.ArgumentParser()
parser.add_argument('--ratios',type=float,nargs='+',default=[.5,.1,.3,.7,.9])
parser.add_argument('--wait-pid',type=int)
parser.add_argument('--retire-scheduler',type=int)
args=parser.parse_args()
if any(r not in (.1,.3,.5,.7,.9) for r in args.ratios):
    parser.error('Unsupported ratio')
STAMP=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
ROOT=Path('logs/launches/stripv11')/('final_only_'+STAMP+'_'+str(os.getpid()))
ROOT.mkdir(parents=True,exist_ok=True)
def completed(model,task,ratio):
    for p in Path('outputs/stripv11',model,task,'stripv11').glob('*/stripv11_metrics.json'):
        try:
            data=json.loads(p.read_text())
            score=data['selected'];budget=data['global_int4_allocation']
            if (score.get('global_budget_fully_applied') and score.get('samples',0)>0
                and abs(budget['requested_fraction']-ratio)<1e-9):
                return data
        except (KeyError,ValueError):pass
    return None
def _table_unlocked():
    import csv
    dest=Path('logs/summaries/stripv11/ratio_comparison')
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for ratio in [.1,.3,.5,.7,.9]:
        for size in ['4B','8B','14B']:
            model='Qwen3-'+size
            row=dict(model=model,int4_fraction=ratio)
            for task in TASKS:
                data=completed(model,task,ratio)
                row[task]=round(data['selected']['accuracy']*100,4) if data else ''
            rows.append(row)
    with (dest/'accuracy_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    from matplotlib.figure import Figure
    import numpy as np
    fig=Figure(figsize=(12,9));ax=fig.subplots()
    vals=np.array([[r[t] if r[t]!='' else np.nan for t in TASKS] for r in rows],dtype=float)
    ax.imshow(vals,aspect='auto',vmin=0,vmax=100,cmap='Blues')
    ax.set_xticks(range(8),[t.upper() for t in TASKS])
    ax.set_yticks(range(len(rows)),[r['model']+' / '+str(r['int4_fraction']) for r in rows])
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,'—' if np.isnan(v) else f'{v:.2f}',ha='center',va='center',color='white' if v>60 else 'black',fontsize=9)
    ax.set_title('STRIPv11 | Complete-split accuracy (%) | Global INT4 channel fractions')
    fig.tight_layout();fig.savefig(dest/'accuracy_comparison.png',dpi=160)
def table():
    dest=Path('logs/summaries/stripv11/ratio_comparison')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.update.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _table_unlocked()
if args.wait_pid:
    print('WAIT existing model pid',args.wait_pid,flush=True)
    while Path('/proc',str(args.wait_pid)).exists():
        time.sleep(10)
if args.retire_scheduler:
    import signal
    # The old scheduler is stopped and the retained experiment has finished.
    os.kill(args.retire_scheduler,signal.SIGTERM)
    os.kill(args.retire_scheduler,signal.SIGCONT)
table()
for ratio in args.ratios:
    for size in ['4B','8B','14B']:
        model='Qwen3-'+size
        for task in TASKS:
            if completed(model,task,ratio):
                print('SKIP completed',model,ratio,task,flush=True);continue
            needed={'4B':20000,'8B':35000,'14B':60000}[size]
            while int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free','--format=csv,noheader,nounits']))<needed:
                time.sleep(30)
            version=f'stripv11_two_mlps_global_int4_{str(ratio).replace(".","p")}_{model.lower()}_final_only_{STAMP}'
            env=dict(os.environ,GPU_ID='1',CUDA_VISIBLE_DEVICES='1',TASKS=task,MODEL_NAME_OR_PATH='Qwen/'+model,VERSION=version)
            print('START',model,ratio,task,flush=True)
            with (ROOT/f'{model}_{ratio}_{task}.log').open('w') as log:
                result=subprocess.run(['bash','cmd/stripv11_reasoning/qwen3_4b.sh',
                    '--stripv11_global_int4_fraction',str(ratio),'--stripv11_round_global_budget',
                    '--stripv11_final_eval_only','--per_device_eval_batch_size','1'],env=env,stdout=log,stderr=subprocess.STDOUT)
            print('END',model,ratio,task,'exit',result.returncode,flush=True)
            table()
