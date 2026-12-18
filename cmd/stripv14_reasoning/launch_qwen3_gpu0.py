"""Three GPU0 model lanes; each executes savings 0.2 -> 0.3 -> 0.4 -> 0.5."""
import argparse,json,subprocess,shlex,os,hashlib,shutil,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
PYTHON='/dataspace/P78123011/miniconda3/envs/py31014/bin/python'

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default=None)
    p.add_argument('--history-run',default='v13_gisp_accel_20261217_153430')
    p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    run=args.run or 'v14_qwen3_history_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
    if Path(run).name!=run or run in ('.','..'):p.error('Invalid run name')
    root=Path('logs/launches/stripv14')/run;root.mkdir(parents=True,exist_ok=True)
    manifest=dict(version='stripv14',run=run,gpu=0,models=['Qwen/Qwen3-4B','Qwen/Qwen3-8B','Qwen/Qwen3-14B'],
        savings_order=[.2,.3,.4,.5],model_lanes='concurrent',ratio_order='sequential within each model',
        baselines='Read-only historical BF16/INT8/INT4 and available V13 mixed-precision data',
        baseline_history_run=args.history_run,baseline_official_evaluation_reexecuted=False,
        training_teacher_forward='Required on V14 training-only search/verify splits; not a baseline official-test rerun',
        resource_measurements='Warm prefill/decode forward plus full likelihood-loop time and GPU peaks',
        timing_conditions='GPU0 model lanes concurrent; historical timings have different contention/compilation',commands=[])
    from methods.stripv14.history import update
    from methods.stripv14.plots import plot
    for model in manifest['models']:
        name=model.split('/')[-1];lane=name.lower().replace('-','_')
        summary=Path('logs/summaries/stripv14')/name/'structural'/run
        update(summary,model,args.history_run);plot(summary)
        command=[PYTHON,'-u','run_stripv14.py','--model',model,'--savings','0.2','0.3','0.4','0.5',
            '--run',run,'--device','cuda','--batch','4','--baseline-history-run',args.history_run]
        log=root/(lane+'.log');script=root/(lane+'.sh')
        env=dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',
            HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',MPLCONFIGDIR='/tmp/v14-'+lane)
        lines=['#!/usr/bin/env bash','set -euo pipefail','cd '+shlex.quote(str(ROOT))]
        lines+=['export '+key+'='+shlex.quote(value) for key,value in env.items()]
        lines+=['exec '+shlex.join(command)+' >'+shlex.quote(str(log))+' 2>&1']
        script.write_text('\n'.join(lines)+'\n')
        session='stripv14_'+lane+'_gpu0'
        manifest['commands'].append(dict(model=model,session=session,command=command,log=str(log),summary=str(summary)))
    # Snapshot before spawning, so every lane sees the same recorded implementation.
    hashes={}
    files=list(Path('methods/stripv14').glob('*.py'))+[Path('run_stripv14.py'),Path(__file__).resolve()]
    for path in files:
        relative=path.relative_to(ROOT) if path.is_absolute() else path
        dest=root/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (root/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    Path('logs/launches/stripv14/latest_qwen3_run.txt').write_text(run+'\n')
    if not args.prepare_only:
        for row in manifest['commands']:
            lane=row['model'].split('/')[-1].lower().replace('-','_')
            subprocess.run(['tmux','new-session','-d','-s',row['session'],'-c',str(ROOT),
                'bash '+shlex.quote(str(root/(lane+'.sh')))],check=True)
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
