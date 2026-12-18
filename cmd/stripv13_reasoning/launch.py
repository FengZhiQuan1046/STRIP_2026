"""Start three concurrent model lanes on GPU0 and two ratio lanes on GPU1."""
import json,os,subprocess,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
run=sys.argv[1] if len(sys.argv)>1 else 'v13_gisp_accel_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
root=Path('logs/launches/stripv13')/run;root.mkdir(parents=True,exist_ok=True)
base=['baselinebf16','baseline8bit','baseline4bit'];svd=['activation','semantic','sensitivity']
qwen=['Qwen/Qwen3-4B','Qwen/Qwen3-8B','Qwen/Qwen3-14B']
lanes=[dict(lane='qwen_low_gpu1',gpu=1,models=qwen,ratios=[.1,.3],methods=base),
       dict(lane='qwen_high_gpu1',gpu=1,models=qwen,ratios=[.5,.7,.9],methods=svd)]
for tag,model in [('llama31','meta-llama/Llama-3.1-8B-Instruct'),('llama2','meta-llama/Llama-2-7b-hf'),('mistral03','mistralai/Mistral-7B-v0.3')]:
    lanes.append(dict(lane=tag+'_gpu0',gpu=0,models=[model],ratios=[.1,.3,.5,.7,.9],methods=base+svd))
manifest=dict(version='v13',run=run,lanes=lanes,total_jobs=528,datasets=8,
    evaluation='GISP local harness 0.4.2; 0-shot; complete canonical evaluation splits',
    changes='Continuation scoring, canonical dataset sources, fused accel kernels; independent from V11/V12 outputs')
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
Path('logs/launches/stripv13/latest_run.txt').write_text(run+'\n')
subprocess.run([sys.executable,'-m','methods.stripv13.stripv13_plots',run],check=True)
for lane in lanes:
    session='stripv13_'+lane['lane']
    command=[sys.executable,'-u','cmd/stripv13_reasoning/worker.py','--run',run,'--lane',lane['lane'],
        '--gpu',str(lane['gpu']),'--models',*lane['models'],'--ratios',*[str(r) for r in lane['ratios']],
        '--methods',*lane['methods']]
    # A generated shell script contains only locally generated, shell-quoted arguments.
    import shlex
    script=root/(lane['lane']+'.sh')
    script.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+'\nexec '+
        shlex.join(command)+' >'+shlex.quote(str(root/(lane['lane']+'.log')))+' 2>&1\n')
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),'bash '+shlex.quote(str(script))],check=True)
print(json.dumps(manifest,indent=2))
