"""Canonical STRIP paths, including direct Python invocations.

Repository logs always follow logs/<mode>/<model>/<dataset>/<run>.
Custom external paths (for example temporary test directories) remain supported.
"""
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def model_name(identifier):
    value=str(identifier).rstrip('/').rsplit('/',1)[-1]
    value=re.sub(r'[^a-zA-Z0-9._-]','_',value)
    if not value or value in ('.','..'):raise ValueError('Cannot derive a model directory name')
    return value


def relative(path,root):
    try:return Path(path).resolve().relative_to(root).parts
    except ValueError:return None


def normalize(args):
    mode=str(args.mode).lower()
    if not mode.startswith('stripv'):return args
    model=model_name(args.model_name_or_path)
    task=getattr(args,'task_name',None) or getattr(args,'dataset_name',None)
    if not task:return args
    version=getattr(args,'version',None) or 'default'
    old_log=getattr(args,'log_dir',None)
    old_output=getattr(args,'output_dir',None)
    if old_log is not None:
        parts=relative(old_log,ROOT/'logs')
        if parts is not None:
            if task in parts:
                suffix=parts[parts.index(task)+1:]
            else:
                suffix=parts[-1:] if parts and parts[-1] not in (mode,model) else ()
            args.log_dir=str(ROOT/'logs'/mode/model/task/Path(*(suffix or (version,))))
    if old_output is not None:
        parts=relative(old_output,ROOT/'outputs')
        if parts is not None:
            layout=next((i for i,p in enumerate(parts) if p in ('backbone','generation')),None)
            if layout is not None:
                suffix=parts[layout:]
            else:
                suffix=('backbone',task,version)
            args.output_dir=str(ROOT/'outputs'/mode/model/Path(*suffix))
    if getattr(args,'statistics_dir',None) in (old_output,'outputs/statistics'):
        args.statistics_dir=args.output_dir
    return args
