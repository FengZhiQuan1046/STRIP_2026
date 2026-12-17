"""Pause only existing GPU0 experiment trees, benchmark, and resume them on exit."""
import os,sys,json,signal,subprocess,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
run='v13_attention25_mlp50_groupdot_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
root=Path('logs/launches/stripv13')/run;root.mkdir(parents=True,exist_ok=True)
sessions=['stripv13_llama2_gpu0','stripv13_llama31_gpu0','stripv13_mistral03_gpu0']
processes={int(p):int(pp) for p,pp in (s.split() for s in subprocess.check_output(['ps','-eo','pid=,ppid=']).decode().splitlines())}
roots=[]
for session in sessions:
 result=subprocess.run(['tmux','display-message','-p','-t',session,'#{pane_pid}'],capture_output=True,text=True)
 if result.returncode==0:roots.append(int(result.stdout.strip()))
pids=set(roots)
while True:
 new={p for p,pp in processes.items() if pp in pids}-pids
 if not new:break
 pids.update(new)
paused=[];child=None

def stop_signal(sig,frame):
 if child is not None and child.poll() is None:child.terminate()
 raise KeyboardInterrupt
signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
try:
 for pid in roots+sorted(pids-set(roots)):
  try:
   stat=Path('/proc',str(pid),'stat').read_text();start=stat[stat.rfind(')')+2:].split()[19]
   if stat[stat.rfind(')')+2:].split()[0] in ('T','t'):continue
   os.kill(pid,signal.SIGSTOP);paused.append(dict(pid=pid,start_time=start))
  except (ProcessLookupError,FileNotFoundError):pass
 (root/'paused_processes.json').write_text(json.dumps(paused,indent=2)+'\n')
 print('Paused GPU0 workers:',roots,flush=True)
 time.sleep(3)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',
          HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',MPLCONFIGDIR='/tmp/v13-attention-benchmark-mpl')
 command=[sys.executable,'-u','-m','accel.benchmark_attention','--run',run]
 (root/'command.json').write_text(json.dumps(command,indent=2)+'\n')
 child=subprocess.Popen(command,env=env)
 code=child.wait()
 if code:raise RuntimeError(f'Benchmark failed with exit {code}')
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 resumed=[]
 for row in reversed(paused):
  try:
   stat=Path('/proc',str(row['pid']),'stat').read_text();start=stat[stat.rfind(')')+2:].split()[19]
   if start==row['start_time']:os.kill(row['pid'],signal.SIGCONT);resumed.append(row['pid'])
  except (ProcessLookupError,FileNotFoundError):pass
 (root/'resumed_processes.json').write_text(json.dumps(resumed,indent=2)+'\n')
 print('Resumed GPU0 workers:',resumed,flush=True)
