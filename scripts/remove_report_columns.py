"""Remove named Markdown table columns, including updates from an existing process."""
import argparse,json,time
from pathlib import Path

def strip_columns(text,names):
    output=[];keep=None
    for line in text.splitlines():
        if not line.lstrip().startswith('|'):
            keep=None;output.append(line);continue
        cells=[c.strip() for c in line.strip().strip('|').split('|')]
        if any(c in names for c in cells):keep=[i for i,c in enumerate(cells) if c not in names]
        if keep is not None:
            if any(i>=len(cells) for i in keep):return text
            line='| '+' | '.join(cells[i] for i in keep)+' |'
        output.append(line)
    return '\n'.join(output)+'\n'

def update(path,names):
    text=path.read_text();changed=strip_columns(text,names)
    if text!=changed:
        temp=path.with_name('.'+path.name+'.columns.tmp')
        temp.write_text(changed);temp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('--columns',nargs='+',required=True)
    p.add_argument('--watch-status',type=Path);args=p.parse_args();terminal=None
    while True:
        if args.report.exists():update(args.report,set(args.columns))
        if args.watch_status is None:break
        try:finished=json.loads(args.watch_status.read_text()).get('status') in ('complete','failed')
        except (FileNotFoundError,json.JSONDecodeError):finished=False
        terminal=terminal or time.monotonic() if finished else None
        if terminal is not None and time.monotonic()-terminal>=2:
            if args.report.exists():update(args.report,set(args.columns))
            break
        time.sleep(.5)

if __name__=='__main__':main()
