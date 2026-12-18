"""Resumable V13 queue with separate GPU/model lanes and protocol-safe completion."""
import argparse,json,os,subprocess,time,fcntl,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--gpu',type=int,required=True)
p.add_argument('--models',nargs='+',required=True);p.add_argument('--ratios',nargs='*',type=float,default=[])
p.add_argument('--methods',nargs='*',default=[]);p.add_argument('--lane',required=True);args=p.parse_args()
root=Path('logs/launches/stripv13')/args.run/args.lane;root.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
    TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
    HF_EVALUATE_CACHE='/workspace/P78123011/cache/evaluate',HF_MODULES_CACHE='/workspace/P78123011/cache/modules',
    MPLCONFIGDIR='/tmp/stripv13-mpl-'+args.lane)
jobs=[]
for method in args.methods:
 for model in args.models:
  for task in TASKS:jobs.append((model,task,method,None))
for ratio in args.ratios:
 for model in args.models:
  for task in TASKS:jobs.append((model,task,'ratio',ratio))
failures=[]
jobs.sort(key=lambda job: 0 if job[2].startswith('baseline') else 1 if job[2]=='ratio' else 2)
for model,task,method,ratio in jobs:
    key=f'ratio_{ratio:g}' if method=='ratio' else method
    path=Path('outputs/stripv13')/model.split('/')[-1]/task/key/args.run/'metrics.json'
    if path.exists():
        data=json.loads(path.read_text())
        if data.get('version')=='v13' and data.get('run')==args.run and data.get('evaluation_protocol'):
            print('SKIP',model,task,key,flush=True);continue
    needed=58000 if '14B' in model else 26000 if '8B' in model or '7B' in model or '7b' in model else 18000
    command=[sys.executable,'-u','run_stripv13.py','--model',model,'--task',task,'--method',method,'--run',args.run,'--batch','4']
    if ratio is not None:command+=['--ratio',str(ratio)]
    logfile=root/f'{model.split("/")[-1]}_{task}_{key}.log'
    code=1
    for attempt in range(3):
        command[-1]=str(max(1,4//(2**attempt)))
        with Path(f'/tmp/stripv13-gpu{args.gpu}-start.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            while int(subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits']))<needed:
                time.sleep(15)
            print('START',model,task,key,'attempt',attempt+1,flush=True)
            with logfile.open('a') as log:
                log.write(json.dumps(dict(command=command,attempt=attempt+1),indent=2)+'\n');log.flush()
                child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            # Serialize model loading reservations, while evaluation runs concurrently.
            for _ in range(25):
                if child.poll() is not None:break
                time.sleep(1)
        code=child.wait()
        print('END',model,task,key,'exit',code,flush=True)
        if code==0:break
        if 'out of memory' not in logfile.read_text().lower():break
        time.sleep(30)
    if code:failures.append(dict(model=model,task=task,method=key,exit=code,log=str(logfile)))
    (root/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    subprocess.run([sys.executable,'-m','methods.stripv13.stripv13_plots',args.run],env=env)
print('QUEUE FINISHED',len(jobs),'jobs;',len(failures),'failures',flush=True)
if failures:sys.exit(1)
