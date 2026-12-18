"""Stop only one V14 campaign at an explicit timezone-aware deadline."""
import argparse,json,os,signal,subprocess,time
from datetime import datetime
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--at',required=True)
    args=p.parse_args();deadline=datetime.fromisoformat(args.at)
    if deadline.tzinfo is None:p.error('--at requires a timezone offset')
    root=Path('logs/launches/stripv14')/args.run
    manifest=json.loads((root/'manifest.json').read_text())
    while (remaining:=(deadline-datetime.now(deadline.tzinfo)).total_seconds())>0:
        time.sleep(min(30,remaining))
    sessions=['stripv14_qwen3_'+g+'_gpu'+str(gpu) for g,gpu in manifest['group_gpus'].items()]
    groups=set()
    for session in sessions:
        result=subprocess.run(['tmux','list-panes','-t',session,'-F','#{pane_pid}'],capture_output=True,text=True)
        for pid in result.stdout.splitlines():
            try:groups.add(os.getpgid(int(pid)))
            except ProcessLookupError:pass
    # Capture exact campaign workers/children before terminating their drivers.
    rows=subprocess.check_output(['ps','-eo','pid=,pgid=,args='],text=True).splitlines()
    campaign_runs={args.run,*manifest['group_runs'].values()}
    for row in rows:
        fields=row.split(None,2)
        if len(fields)!=3:continue
        pid,pgid,command=fields
        if 'deadline.py' in command:continue
        tokens=command.split()
        if '--run' in tokens and any(r in tokens for r in campaign_runs) and any(x in command for x in ('run_stripv14.py','grouped_qwen3_gpu0.py')):
            groups.add(int(pgid))
    groups.discard(os.getpgrp())
    for pgid in groups:
        try:os.killpg(pgid,signal.SIGTERM)
        except ProcessLookupError:pass
    time.sleep(5)
    for pgid in groups:
        try:os.killpg(pgid,signal.SIGKILL)
        except ProcessLookupError:pass
    for session in sessions:
        subprocess.run(['tmux','kill-session','-t',session],capture_output=True)
    subprocess.run(['tmux','kill-session','-t','stripv14_comparison_watch'],capture_output=True)
    subprocess.run([os.sys.executable,'scripts/watch_stripv14_comparisons.py','--run',args.run,'--compression',manifest['compression'],'--scores-only','--once'],check=True)
    result=dict(event='deadline_stopped',run=args.run,deadline=args.at,stopped_at=datetime.now(deadline.tzinfo).isoformat(),process_groups=sorted(groups),policy='Completed dataset files preserved; incomplete evaluations interrupted')
    (root/'deadline_status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
