"""Two fresh ratio lanes, with a model barrier: both 4B groups, then 8B, then 14B."""
import argparse,json,os,sys,signal,subprocess,time,shlex,hashlib,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
MODELS=['Qwen/Qwen3-4B','Qwen/Qwen3-8B','Qwen/Qwen3-14B']
GROUPS={'low':[.2,.3],'high':[.4,.5]}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def worker(run,group):
    root=Path('logs/launches/stripv14')/run;manifest=json.loads((root/'manifest.json').read_text())
    GROUPS=manifest['groups']
    child=None;current=None
    def interrupted(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        for i,model in enumerate(MODELS):
            name=model.split('/')[-1];current=name
            if i and not manifest.get('independent_model_lanes',False):
                previous=MODELS[i-1].split('/')[-1]
                print(json.dumps(dict(event='wait_model_barrier',next_model=name,previous_model=previous),indent=2),flush=True)
                while True:
                    states=[]
                    for lane in GROUPS:
                        path=root/'status'/f'{previous}_{lane}.json'
                        states.append(json.loads(path.read_text()) if path.exists() else None)
                    if any(s and not s['success'] for s in states):raise RuntimeError('Previous model has a failed group; refusing to advance')
                    if all(s and s['success'] for s in states):break
                    time.sleep(5)
            subrun=manifest['group_runs'][group]
            command=[sys.executable,'-u','run_stripv14.py','--model',model,'--savings',*[str(s) for s in GROUPS[group]],
                '--run',subrun,'--compression',manifest.get('compression','structural'),'--device','cuda','--batch','4']
            if not manifest.get('scores_only'):command+=['--baseline-history-run',manifest['history_run']]
            if manifest.get('scores_only'):command+=['--scores-only']
            gpu=manifest.get('group_gpus',{}).get(group,0)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                MPLCONFIGDIR='/tmp/v14-'+group+'-'+name.lower())
            logfile=root/(name+'_'+group+'.log')
            print(json.dumps(dict(event='start_model_group',model=model,group=group,savings=GROUPS[group],command=command),indent=2),flush=True)
            with logfile.open('w') as f:
                child=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT)
            code=child.wait();child=None
            success=code==0
            if success:
                success=all((Path('outputs/stripv14')/name/('save_'+str(s).replace('.','p'))/manifest.get('compression','structural')/subrun/'metrics.json').exists() for s in GROUPS[group])
            write(root/'status'/f'{name}_{group}.json',dict(model=model,group=group,savings=GROUPS[group],success=success,
                exit_code=code,log=str(logfile),finished_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat()))
            print(json.dumps(dict(event='finish_model_group',model=model,group=group,success=success,exit_code=code),indent=2),flush=True)
            if not success:raise RuntimeError(f'{name}/{group} failed; see {logfile}')
    except BaseException as exc:
        write(root/'status'/f'{group}_worker_failure.json',dict(model=current,error=repr(exc),success=False))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()


def alias(link,target):
    link.parent.mkdir(parents=True,exist_ok=True)
    if link.exists() or link.is_symlink():raise FileExistsError(str(link))
    link.symlink_to(os.path.relpath(target.resolve(),link.parent.resolve()),target_is_directory=True)


def launch(run,history_run,compression='hybrid_qkvo_w4',scores_only=False,low_gpu=0,high_gpu=0,parallel_ratios=False):
    GROUPS=({f'ratio_0p{int(s*10)}':[s] for s in [.2,.3,.4,.5]} if parallel_ratios else globals()['GROUPS'])
    group_gpus=({g:(low_gpu if vals[0]<.4 else high_gpu) for g,vals in GROUPS.items()} if parallel_ratios else dict(low=low_gpu,high=high_gpu))
    from methods.stripv14.history import update
    from methods.stripv14.plots import plot
    root=Path('logs/launches/stripv14')/run
    if root.exists():raise FileExistsError('Use a fresh campaign run')
    root.mkdir(parents=True)
    subruns={group:run+'_'+group for group in GROUPS}
    manifest=dict(version='stripv14',run=run,group_gpus=group_gpus,independent_model_lanes=parallel_ratios,scores_only=scores_only,models=MODELS,groups=GROUPS,group_runs=subruns,
        model_order='Each ratio runs 4B then 8B then 14B independently' if parallel_ratios else 'Both groups must finish 4B before either starts 8B; then both finish 8B before 14B',
        compression=compression,algorithm=({'mixed_w4a16':'full_width_mixed_w4a16_v1','hybrid_qkvo_w4':'hybrid_output_error_teacher_kl_v3','structural':'joint_progressive_block_reconstruction_v2'}[compression]),evaluation='Unchanged GISP zero-shot continuation scoring',fresh_restart=True,history_run=history_run,baseline_official_evaluation_reexecuted=False,
        baselines='Read-only existing BF16/INT8/INT4 and available V13 MLP mixed precision',
        aliases='Campaign paths link to group-specific source runs; no scores moved or overwritten',
        resources='Disabled: reasoning scores only' if scores_only else 'Warm prefill/decode and official likelihood-loop latency/GPU peaks; two concurrent groups')
    write(root/'manifest.json',manifest)
    for model in MODELS:
        name=model.split('/')[-1];canonical=Path('logs/summaries/stripv14')/name/compression/run
        canonical.mkdir(parents=True)
        write(canonical/'campaign_view.json',dict(campaign=run,group_runs=subruns))
        if not scores_only:update(canonical,model,history_run)
        for group,savings in GROUPS.items():
            target_summary=canonical.parent/subruns[group];target_summary.mkdir(parents=True,exist_ok=True)
            for s in savings:
                label='save_'+str(s).replace('.','p')
                alias(canonical/label,target_summary/label)
                for kind in ['outputs','logs']:
                    parent=Path(kind)/'stripv14'/name/label/compression
                    alias(parent/run,parent/subruns[group])
        plot(canonical)
    files=list(Path('methods/stripv14').glob('*.py'))+[Path('run_stripv14.py'),Path(__file__).resolve(),Path('scripts/watch_stripv14_comparisons.py')]
    hashes={}
    for path in files:
        relative=path.relative_to(ROOT) if path.is_absolute() else path
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    write(root/'source_hashes.json',hashes)
    Path('logs/launches/stripv14/latest_qwen3_run.txt').write_text(run+'\n')
    for group in GROUPS:
        command=[sys.executable,'-u',str(Path(__file__).relative_to(ROOT)),'--run',run,'--group',group]
        script=root/(group+'_driver.sh')
        script.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+'\nexec '+shlex.join(command)+
            ' >'+shlex.quote(str(root/(group+'_driver.log')))+' 2>&1\n')
        subprocess.run(['tmux','new-session','-d','-s','stripv14_qwen3_'+group+'_gpu'+str(manifest['group_gpus'][group]),'-c',str(ROOT),'bash '+shlex.quote(str(script))],check=True)
    command=[sys.executable,'-u','scripts/watch_stripv14_comparisons.py','--run',run,'--compression',compression]+(['--scores-only'] if scores_only else [])
    shell='exec env MPLCONFIGDIR=/tmp/v14-grouped-comparison '+shlex.join(command)+' >'+shlex.quote(str(root/'comparison_watch.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s','stripv14_comparison_watch','-c',str(ROOT),shell],check=True)
    print(json.dumps(manifest,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--group');p.add_argument('--compression',choices=['structural','mixed_w4a16','hybrid_qkvo_w4'],default='hybrid_qkvo_w4')
    p.add_argument('--parallel-ratios',action='store_true');p.add_argument('--scores-only',action='store_true');p.add_argument('--low-gpu',type=int,default=0);p.add_argument('--high-gpu',type=int,default=0)
    p.add_argument('--history-run',default='v13_gisp_accel_20261217_153430');args=p.parse_args()
    if args.group:
        if not args.run:p.error('Worker requires --run')
        worker(args.run,args.group)
    else:
        run=args.run or 'v14_qwen3_grouped_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
        if Path(run).name!=run or run in ('.','..'):p.error('Invalid run')
        launch(run,args.history_run,args.compression,args.scores_only,args.low_gpu,args.high_gpu,args.parallel_ratios)

if __name__=='__main__':main()
