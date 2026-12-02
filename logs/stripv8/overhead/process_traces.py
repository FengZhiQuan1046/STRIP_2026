"""Attribute actual CUDA kernel events through launch correlation and autograd sequence IDs."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent


def write_csv(path, rows):
    if not rows:return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def inside(regions, timestamp):
    return [r for r in regions if r['ts']<=timestamp<=r['ts']+r.get('dur',0)]


def owners(name):
    if name.startswith('UNATTRIBUTED'):return [name]
    result=['<root>']
    if name!='<root>':
        parts=name.split('.')
        result += ['.'.join(parts[:index]) for index in range(1,len(parts)+1)]
    return result


def process(path):
    events=json.load(gzip.open(path,'rt'))['traceEvents']
    regions=defaultdict(list)
    for event in events:
        if event.get('cat')=='user_annotation' and event.get('name','').startswith('module::'):
            regions[event['tid']].append(event)
    launches={event['args']['correlation']:event for event in events
              if event.get('cat') in ('cuda_runtime','cuda_driver') and 'correlation' in event.get('args',{})}
    sequence_owner={}
    for event in events:
        seq=event.get('args',{}).get('Sequence number')
        if seq is None or not event.get('name','').startswith('aten::'):continue
        parents=inside(regions[event['tid']],event['ts'])
        if parents:
            owner=max(parents,key=lambda item:item['ts'])['name'].removeprefix('module::')
            sequence_owner[seq]=owner
    backward=defaultdict(list)
    for event in events:
        if event.get('name','').startswith('autograd::engine::evaluate_function:'):
            backward[event['tid']].append(event)
    kernels=defaultdict(list)
    inclusive=defaultdict(lambda:dict(forward_us=0.,backward_us=0.,forward_count=0,backward_count=0))
    exclusive=defaultdict(lambda:dict(forward_us=0.,backward_us=0.,forward_count=0,backward_count=0))
    attribution=[]
    activities=defaultdict(lambda:dict(count=0,total_us=0.))
    for event in events:
        category=event.get('cat')
        if category in ('kernel','gpu_memset','gpu_memcpy'):
            activities[category]['count']+=1
            activities[category]['total_us']+=event.get('dur',0)
        if category!='kernel':continue
        name,duration=event['name'],event['dur']
        kernels[name].append(duration)
        launch=launches.get(event.get('args',{}).get('correlation'))
        owner='UNATTRIBUTED';phase='forward'
        if launch:
            parents=inside(regions[launch['tid']],launch['ts'])
            if parents:
                owner=max(parents,key=lambda item:item['ts'])['name'].removeprefix('module::')
            else:
                engine=inside(backward[launch['tid']],launch['ts'])
                if engine:
                    phase='backward'
                    node=min(engine,key=lambda item:item['dur'])
                    owner=sequence_owner.get(node.get('args',{}).get('Sequence number'),'UNATTRIBUTED_BACKWARD')
        exclusive[owner][phase+'_us']+=duration
        exclusive[owner][phase+'_count']+=1
        for ancestor in owners(owner):
            inclusive[ancestor][phase+'_us']+=duration
            inclusive[ancestor][phase+'_count']+=1
        attribution.append(dict(kernel=name,duration_us=duration,phase=phase,owner=owner,
                                correlation=event.get('args',{}).get('correlation')))
    rows=[]
    for name,values in inclusive.items():
        direct=exclusive[name]
        rows.append(dict(name=name,forward_kernel_busy_us=values['forward_us'],
                         backward_kernel_busy_us=values['backward_us'],
                         forward_kernel_count=values['forward_count'],backward_kernel_count=values['backward_count'],
                         exclusive_forward_kernel_us=direct['forward_us'],exclusive_backward_kernel_us=direct['backward_us']))
    total=sum(sum(values) for values in kernels.values())
    assert abs(total-sum(row['duration_us'] for row in attribution))<.01
    assert abs(total-sum(values['forward_us']+values['backward_us'] for values in exclusive.values()))<.01
    stem=path.name.removesuffix('_trace.json.gz')
    write_csv(HERE/f'{stem}_kernels.csv',[
        dict(name=name,count=len(values),total_us=sum(values),median_us=statistics.median(values),maximum_us=max(values))
        for name,values in kernels.items()])
    write_csv(HERE/f'{stem}_module_kernel_attribution.csv',rows)
    write_csv(HERE/f'{stem}_kernel_launch_attribution.csv',attribution)
    write_csv(HERE/f'{stem}_gpu_activity.csv',[dict(category=key,**values)for key,values in activities.items()])
    operators=HERE/f'{stem}_operators.csv'
    if operators.exists():
        with operators.open() as stream:
            # key_averages separates CPU ranges from same-named GPU annotations.
            cpu_rows=[row for row in csv.DictReader(stream) if float(row['cpu_total_us'])>0]
        write_csv(operators,cpu_rows)
    return dict(trace=path.name,kernels=sum(len(values) for values in kernels.values()),kernel_total_us=total,
                unattributed_us=sum(values['forward_us']+values['backward_us'] for name,values in exclusive.items()
                                    if name.startswith('UNATTRIBUTED')))


def main():
    results=[process(path) for path in sorted(HERE.glob('*_trace.json.gz'))]
    (HERE/'trace_validation.json').write_text(json.dumps(results,indent=2))
    print('Validated actual CUDA kernel attribution for',len(results),'traces')


if __name__=='__main__':main()
