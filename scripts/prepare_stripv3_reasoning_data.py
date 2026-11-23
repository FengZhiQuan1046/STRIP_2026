import json
from pathlib import Path
from datasets import Dataset
from reasoning_data import task_to_info
from stripv3_data import format_rows, check_disjoint
cache=Path('/dataspace/P78123011/cache')
root=Path('data/stripv3')
for task,(repo,subset,train_split,eval_split,_) in task_to_info.items():
    folder=cache/(repo.replace('/','___').replace('Winogrande','winogrande'))
    candidates=list(folder.glob(f'{subset or "default"}/*/*'))
    candidates=[p for p in candidates if p.is_dir() and list(p.glob(f'*-{train_split}.arrow'))]
    if len(candidates)!=1: raise ValueError((task,candidates))
    source=candidates[0]
    pools={}
    for name,split in [('train',train_split),('eval',eval_split)]:
        files=sorted(source.glob(f'*-{split}.arrow'))
        raw=[row for f in files for row in Dataset.from_file(str(f))]
        # Remove ambiguous duplicate prompts, retaining the original benchmark evaluation rows otherwise.
        from task_data import format_example
        from stripv3_data import canonical
        answers={}
        for r in raw:
            prompt,response=format_example(r,task)
            answers.setdefault(canonical(prompt),set()).add(response)
        clean=[r for r in raw if len(answers[canonical(format_example(r,task)[0])])==1]
        pools[name]=format_rows(clean,task)
        print(task,name,'raw',len(raw),'unique_unambiguous',len(pools[name]),flush=True)
    eval_ids={r['id'] for r in pools['eval']}
    overlap=sum(r['id'] in eval_ids for r in pools['train'])
    pools['train']=[r for r in pools['train'] if r['id'] not in eval_ids]
    check_disjoint(pools)
    (root/task).mkdir(parents=True,exist_ok=True)
    for name,rows in pools.items():
        (root/task/f'{name}.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
    print(task,'removed_train_overlap',overlap,flush=True)
