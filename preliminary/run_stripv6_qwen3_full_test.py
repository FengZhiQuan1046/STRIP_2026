#!/usr/bin/env python3
"""Run unchanged STRIPv6 on Qwen3-4B, auditing every curve point on the full evaluation split."""
import argparse,csv,hashlib,json,math,re,sys,traceback,textwrap
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide as _reading_guide

def add_reading_guide(fig,notes):
    _reading_guide(fig,[line for note in notes for line in textwrap.wrap(note,width=int(fig.get_size_inches()[0]*11))])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'preliminary/results/stripv6_qwen3_4b_full_test_v1'
TASKS=['arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande']
EXPECTED={'arcc':1172,'arce':2376,'boolq':3270,'hellaswag':10042,'obqa':500,'piqa':1838,'siqa':1954,'winogrande':1267}
EPOCHS=dict(zip(TASKS,[14,5,4,3,12,5,3,3]))
LENGTH=dict(zip(TASKS,[200,200,900,360,128,240,128,240]))
BATCH=dict(zip(TASKS,[8,8,8,4,8,4,8,8]))
LR=dict(zip(TASKS,[8e-5,8e-5,8e-5,8e-5,1e-4,8e-5,9e-5,8e-5]))
WARMUP=dict(zip(TASKS,[200,200,800,2000,500,400,500,500]))
EVAL_STEPS=dict(zip(TASKS,[100,100,100,2000,300,1000,1000,500]))


def save(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); tmp.replace(path)


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).open() if line.strip()]
def fingerprint(data):
    h=hashlib.sha256()
    for i,row in enumerate(data): h.update(json.dumps([i,row['prompt'],row['response']],ensure_ascii=False,separators=(',',':')).encode())
    return h.hexdigest()


def prepare():
    from huggingface_hub import snapshot_download
    from data_processing.task_data import REASONING
    snapshot=Path(snapshot_download('Qwen/Qwen3-4B',cache_dir=ROOT.parent/'cache',local_files_only=True))
    tasks={}
    for task in TASKS:
        train=ROOT/'data/stripv3'/task/'train.jsonl'
        evaluation=OUT/'data/siqa_full_eval.jsonl' if task=='siqa' else ROOT/'data/stripv3'/task/'eval.jsonl'
        tr,ev=rows(train),rows(evaluation); assert len(ev)==EXPECTED[task],(task,len(ev))
        assert len(tr)>656
        for row in tr+ev:
            response=row['response'].strip()
            if task=='boolq': assert response in ['yes','no']
            else: assert response in re.findall(r'^([A-E1-5]):',row['prompt'],re.M),(task,response)
        label_names=['no','yes'] if task=='boolq' else sorted({r['response'].strip() for r in tr})
        classes=max(len(re.findall(r'^([A-E1-5]):',r['prompt'],re.M)) for r in tr+ev) if task in ['arcc','arce'] else len(label_names)
        eval_labels=[re.findall(r'^([A-E1-5]):',r['prompt'],re.M).index(r['response'].strip()) if task in ['arcc','arce'] else label_names.index(r['response'].strip()) for r in ev]
        split='test' if task in ['arcc','arce','obqa'] else 'validation'
        tasks[task]=dict(train_file=str(train),eval_file=str(evaluation),train_rows=len(tr),eval_rows=len(ev),source_split=split,
            evaluation_fingerprint=fingerprint(ev),label_names=label_names,num_labels=classes,label_histogram=dict(Counter(r['response'].strip() for r in ev)),
            registry_source=list(REASONING[task]),training_epochs=EPOCHS[task],source_max_length=LENGTH[task],batch_size=BATCH[task],
            train_eval_identical_prompt_count=len({r['prompt'] for r in tr}&{r['prompt'] for r in ev}))
        save(OUT/task/'eval_manifest.json',dict(source=str(evaluation),fingerprint=fingerprint(ev),examples=[dict(index=i,id=r['id'],label=label,reference=r['response'].strip()) for i,(r,label) in enumerate(zip(ev,eval_labels))]))
    save(OUT/'data_manifest.json',dict(model='Qwen/Qwen3-4B',snapshot=str(snapshot),revision=snapshot.name,tasks=tasks,
        scope='All examples in the complete local labeled evaluation splits; SIQA recovered from full lighteval/siqa validation with duplicates retained.',
        protocol='Same STRIPv6 optimizer/search settings. Local full prompt/response files replace the unavailable legacy Arrow datasets. Existing stripv6_runtime.py is not edited.'))
    report(); print('Full-split data manifest prepared:',{t:d['eval_rows'] for t,d in tasks.items()},flush=True)


def classification_data(task,manifest):
    from datasets import Dataset,DatasetDict
    import run_reasoning as rr
    meta=manifest['tasks'][task]; result={}
    for role,path in [('train',meta['train_file']),(meta['source_split'],meta['eval_file'])]:
        data=rows(path)
        if role==meta['source_split']: assert fingerprint(data)==meta['evaluation_fingerprint'] and len(data)==meta['eval_rows']
        converted=[]
        for row in data:
            x={key:row[key] for key in ('id','prompt','response')}; response=row['response'].strip(); choices=re.findall(r'^([A-E1-5]):',row['prompt'],re.M)
            x['choices']={'label':choices}
            key=rr.task_to_info[task][4]; x[key]=(response=='yes') if task=='boolq' else response
            converted.append(x)
        result[role]=Dataset.from_list(converted)
    return DatasetDict(result)


def task_state(task,state,**extra):
    save(OUT/task/'status.json',dict(state=state,**extra)); save(OUT/'status.json',dict(state='running',task=task,phase=state)); report()


def plot_points(points,task,log_dir,accuracy_label='Full evaluation accuracy'):
    meta=read(OUT/'data_manifest.json')['tasks'][task]; expected=meta['eval_rows']
    assert all(int(p['samples'])==expected for p in points),'Curve point evaluated an incomplete split'
    root=OUT/task; metrics=[]
    for p in points:
        q=dict(p,evaluation_fingerprint=meta['evaluation_fingerprint'],source_split=meta['source_split']); metrics.append(q)
    save(root/'curve_points.json',metrics)
    keys=sorted(set(k for p in metrics for k in p))
    with (root/'curve_points.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(metrics)
    fig,ax=plt.subplots(figsize=(12,5)); x=[p['pruned_matrices'] for p in points]; y=[p['accuracy']*100 for p in points]
    ax.plot(x,y,'o-',label=f'Full labeled evaluation split: N={expected:,}',color='tab:blue')
    for p,v in zip(points,y): ax.annotate(f"{p['retention_percent']}%",(p['pruned_matrices'],v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
    ax.set(xlabel='Cumulative projection matrices processed by STRIPv6',ylabel='Full-split classification accuracy (%)',title=f"Qwen3-4B | {task.upper()} | complete {meta['source_split']} split",xticks=x)
    ax.set_ylim(max(0,min(y)-5),min(100,max(y)+5)); ax.grid(alpha=.25); ax.legend(fontsize=8)
    add_reading_guide(fig,[
        'Each blue point is a NEW evaluation of every labeled example in the same complete split. No search/verification subset accuracy is plotted.',
        'X counts processed Q/K/V/O/Up/Down backbone matrices: sixteen per round, except the final smaller cohort. X=0 is the trained, unpruned LoRA baseline.',
        'Y is correct predictions / all evaluation examples, in percent. All points must have identical sample counts and the same saved ordered data fingerprint.',
        'Text above a point is the retained DEU-rank percentage for the cohort added in that round, not cumulative model retention or parameter-byte compression.',
        f"Source split is {meta['source_split']}; tasks without public labeled test answers use their complete labeled validation split. This dataset has {expected:,} examples.",
        'The classifier head and rank-32 LoRA remain active. The original STRIPv6 search algorithm is unchanged; processed factors can occupy more bytes than dense weights.'
    ])
    temporary=root/'.accuracy.tmp.png'; fig.savefig(temporary,dpi=170); plt.close(fig); temporary.replace(root/'cumulative_pruning_accuracy.png')
    report()


def plot_mix(rounds,task,log_dir):
    names=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj']; labels=['Query (Q)','Key (K)','Value (V)','Attention output (O)','MLP Up','MLP Down']
    fig,ax=plt.subplots(figsize=(12,5)); x=np.array([r['round'] for r in rounds]); bottom=np.zeros(len(x))
    for name,label in zip(names,labels):
        v=np.array([r['projection_counts'].get(name,0)/sum(r['projection_counts'].values()) for r in rounds]); ax.bar(x,v,bottom=bottom,label=label); bottom+=v
    ax.set(title=f'Qwen3-4B | {task.upper()} | processed projections per round',xlabel='Pruning round (1 = first cohort)',ylabel='Fraction of newly processed matrices',ylim=(0,1),xticks=x); ax.legend(ncols=3,fontsize=8)
    add_reading_guide(fig,['Each bar describes only the newly processed cohort in that round. Colored segments are matrix counts divided by the cohort size.',
        'Q/K/V/O are attention projections; Up/Down are MLP projections. The gate is not pruned. This plot describes scope, not accuracy or parameter savings.'])
    fig.savefig(OUT/task/'pruning_projection_mix.png',dpi=170); plt.close(fig)


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=read(OUT/'data_manifest.json') if (OUT/'data_manifest.json').exists() else {'tasks':{}}
    lines=['# STRIPv6 on Qwen3-4B: every curve point uses the full labeled evaluation split','',
        '## Protocol','',
        '- Model: cached Qwen/Qwen3-4B revision '+manifest.get('revision','pending')+'. Physical GPU1; one new tmux session runs all eight tasks sequentially. All prior tmux sessions were closed at the user\'s explicit request.','- Reuse run_reasoning.py training and stripv6_runtime.py pruning. Train per-task rank-32 LoRA (alpha 64) on Q/K/V/O/Up/Down plus the classification head, then freeze them for cumulative backbone pruning. No untrained random classifier is treated as the baseline.','- Native basis; guide 16, search 512 and verification 128 examples held out from the training file. Original learning rates, epochs, warmup, weight decay and sequence-length settings are retained. Search/verification accuracies never become points on the full-test curve.','- Every baseline and committed-round point is evaluated on ALL rows of a fixed ordered evaluation file, with no max_eval_samples limit or drop_last. Logits, labels, row IDs, fingerprints and actual sample counts are retained per point.','- Complete local prompt/response data are supplied through a classification-label adapter because the old Arrow cache is absent. Prompts are preserved verbatim; no answer text is appended to inputs. The eight datasets match the existing reasoning data pipeline, but old Llama-3 runs used other dataset variants/prompts, so this is not a matched model-only comparison.','- ARC-C/ARC-E use the full local 1,172/2,376-row evaluation files. SIQA uses the recovered full 1,954-row labeled validation split, retaining duplicated rows rather than the old 1,925-row deduplicated local file. Other tasks use their complete labeled local evaluation files.','- The true source split is listed below. For tasks with unavailable public test labels, the complete labeled validation split is the evaluation set; it is not relabeled as an official test split.','- Plot annotations are the current cohort\'s retained rank percentage. STRIPv6 still prioritizes search accuracy and can expand factor storage; the requested algorithm is unchanged. Parameter-byte counts are preserved alongside accuracy.','- Trained adapters are saved separately for restart and their large adapter.pt files are ignored. Newly accepted factor arrays and per-point logits use centrally ignored NPZ storage; figures, CSV, JSON and Markdown remain visible.','',
        '## Task progress and full-split curves','',
        '| Task | Full labeled source split | Examples per point | Training epochs | State | Completed curve points | Accuracy curve |','|---|---|---:|---:|---|---:|---|']
    for task in TASKS:
        meta=manifest.get('tasks',{}).get(task,{}); status=read(OUT/task/'status.json') if (OUT/task/'status.json').exists() else {'state':'queued'}
        points=read(OUT/task/'curve_points.json') if (OUT/task/'curve_points.json').exists() else []
        link=f'[figure]({task}/cumulative_pruning_accuracy.png)' if points else 'Pending trained baseline'
        lines.append(f"| {task} | {meta.get('source_split','pending')} | {meta.get('eval_rows','pending')} | {EPOCHS[task]} | {status['state']} | {len(points)} | {link} |")
    lines+=['','Every completed task is expected to have 216 target matrices, 14 pruning rounds and 15 points including the baseline. Raw per-task curve_points.csv/json retain samples, accuracy, retention, factor bytes and data fingerprint. Per-point prediction JSON and NPZ logits permit verification of every measurement. The full evaluation curve is monitored only; its accuracy does not choose retention ratios. Repeated monitoring is descriptive, not a new untouched-test generalization claim.','',
        '[Data manifest](data_manifest.json), [stopped tmux audit](closed_tmux_sessions.json), [console log](console.log). Task-specific console logs are stored under each task directory.','']
    (OUT/'report.md').write_text('\n'.join(lines))


def save_adapter(model,args,task):
    target=OUT/'adapters'/task; target.mkdir(parents=True,exist_ok=True)
    weights={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}; assert weights
    tmp=target/'adapter.pt.tmp'; torch.save(weights,tmp); tmp.replace(target/'adapter.pt')
    config=dict(vars(args),mode='lora'); save(target/'run_config.json',config)
    save(target/'checkpoint_metadata.json',dict(model='Qwen/Qwen3-4B',rank=32,alpha=64,parameters=sum(p.numel() for p in weights.values()),purpose='Trained LoRA and classification head before STRIPv6 pruning'))
    task_state(task,'trained_adapter_saved')


def run_task(task):
    import run_reasoning as rr
    import methods.stripv6.stripv6_runtime as sv6
    from core.strip_common import FactorizedLinear
    manifest=read(OUT/'data_manifest.json'); meta=manifest['tasks'][task]; target=OUT/task; target.mkdir(exist_ok=True)
    if (target/'status.json').exists() and read(target/'status.json')['state']=='complete': print(task,'already complete',flush=True); return
    dataset=classification_data(task,manifest)
    original_local=rr.runtime.local_data
    def local_data(args,train_split,eval_split):
        assert args.max_eval_samples is None and args.max_train_samples is None
        assert train_split=='train' and eval_split==meta['source_split']
        assert len(dataset[eval_split])==meta['eval_rows']
        return dataset
    rr.runtime.local_data=local_data
    def preserve_prompts(examples,*_args,**_kwargs): return (list(examples['prompt']),)
    for name in ['data_to_sequence_two_choices','data_to_sequence_three_choices','data_to_sequence_four_choices','data_to_sequence_classification']: setattr(rr,name,preserve_prompts)
    sv6.plot_rounds=plot_points; sv6.plot_projection_mix=plot_mix
    original_run=sv6.run; original_evaluate=sv6.evaluate
    evaluation_manifest=read(target/'eval_manifest.json'); expected_labels=np.array([r['label'] for r in evaluation_manifest['examples']])
    def audited_run(model,guide_loader,eval_loader,args,logger,**kwargs):
        assert len(eval_loader.dataset)==meta['eval_rows'] and not eval_loader.drop_last
        assert len([m for m in model.modules() if hasattr(m,'lora_A') and len(m.lora_A)])==216
        counter=0; seen=set()
        def evaluator(current,loader,device):
            nonlocal counter
            score,pred=original_evaluate(current,loader,device)
            if loader is not eval_loader: return score,pred
            logits,labels=pred; assert score['samples']==meta['eval_rows']==len(labels)
            assert np.array_equal(labels.numpy(),expected_labels),'Evaluation row order or labels changed'
            prefix=f'point_{counter:02d}'; output=target/'full_test_predictions'; output.mkdir(exist_ok=True)
            predictions=logits.argmax(-1).tolist()
            records=[dict(index=i,id=ex['id'],prediction=int(p),reference=int(ex['label']),correct=int(p)==int(ex['label'])) for i,(ex,p) in enumerate(zip(evaluation_manifest['examples'],predictions))]
            save(output/(prefix+'.json'),dict(samples=len(records),accuracy=score['accuracy'],evaluation_fingerprint=meta['evaluation_fingerprint'],predictions=records))
            np.savez_compressed(npz_path(output/(prefix+'_logits.npz')),logits=logits.numpy(),labels=labels.numpy())
            factors=[]
            for name,m in current.named_modules():
                if not hasattr(m,'lora_A') or not len(m.lora_A): continue
                layer=m.base_layer
                if isinstance(layer,FactorizedLinear):
                    factor_path=target/'accepted_factors'/(name+'.npz')
                    if name not in seen:
                        arrays=dict(left=layer.left.detach().float().cpu().numpy(),right=layer.right.detach().float().cpu().numpy())
                        if layer.bias is not None: arrays['bias']=layer.bias.detach().float().cpu().numpy()
                        np.savez_compressed(npz_path(factor_path),**arrays); seen.add(name)
                    factors.append(dict(module=name,rank=layer.left.shape[1],left_shape=list(layer.left.shape),right_shape=list(layer.right.shape),npz=str(npz_path(factor_path).relative_to(ROOT)),original_dtype=str(layer.left.dtype),storage_note='Float32 arrays exactly preserve the original BF16 values'))
            save(output/(prefix+'_factors.json'),dict(processed_matrices=len(factors),factors=factors))
            task_state(task,'full_evaluation_complete',point=counter,samples=score['samples'],accuracy=score['accuracy'])
            if counter==0:
                dense=sum(m.base_layer.weight.numel()*m.base_layer.weight.element_size() for m in current.modules() if hasattr(m,'lora_A') and len(m.lora_A))
                plot_points([dict(round=0,pruned_matrices=0,retention_percent=100,factor_bytes=dense,**score)],task,args.log_dir)
            counter+=1
            return score,pred
        task_state(task,'stripv6_pruning',expected_full_test_samples=meta['eval_rows'])
        result=original_run(model,guide_loader,eval_loader,args,logger,evaluator=evaluator,**kwargs)
        points=read(target/'curve_points.json'); assert counter==len(points)==15 and all(p['samples']==meta['eval_rows'] for p in points)
        assert points[-1]['pruned_matrices']==216
        return result
    sv6.run=audited_run
    args=['--mode','stripv6','--task_name',task,'--model_name_or_path',manifest['snapshot'],'--train_file',meta['train_file'],'--validation_file',meta['eval_file'],
        '--lora_rank','32','--lora_alpha','64','--seed','25252','--max_length',str(LENGTH[task]),'--per_device_train_batch_size',str(BATCH[task]),
        '--per_device_eval_batch_size',str(BATCH[task]),'--eval_steps',str(EVAL_STEPS[task]),'--num_train_epochs',str(EPOCHS[task]),'--num_warmup_steps',str(WARMUP[task]),
        '--learning_rate',str(LR[task]),'--weight_decay','0.1','--torch_dtype','bfloat16','--cache_dir',str(ROOT.parent/'cache'),'--log_dir',str(target/'logs'),
        '--output_dir',str(target),'--statistics_dir',str(target),'--version','stripv6_qwen3_4b_full_test_v1','--target_modules','q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','--skip_plot']
    adapter=OUT/'adapters'/task
    if (adapter/'adapter.pt').exists(): args+=['--adapter_path',str(adapter)]; task_state(task,'resuming_from_trained_adapter')
    else: task_state(task,'training_lora',epochs=EPOCHS[task],train_rows=meta['train_rows']-656)
    save(target/'invocation.json',dict(argv=args,model='Qwen/Qwen3-4B',physical_gpu=1,seed=25252))
    rr.main(args,after_training=lambda model,args:save_adapter(model,args,task))
    task_state(task,'complete',full_test_samples=meta['eval_rows'],curve_points=15)


def preflight():
    import run_reasoning as rr
    from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
    from types import SimpleNamespace
    from core.strip_common import FactorizedLinear
    manifest=read(OUT/'data_manifest.json'); task='arcc'; dataset=classification_data(task,manifest)
    config=AutoConfig.from_pretrained(manifest['snapshot'],num_labels=manifest['tasks'][task]['num_labels'])
    model=AutoModelForSequenceClassification.from_pretrained(manifest['snapshot'],config=config,torch_dtype=torch.bfloat16).to('cuda')
    tokenizer=AutoTokenizer.from_pretrained(manifest['snapshot']); tokenizer.pad_token=tokenizer.eos_token; model.config.pad_token_id=tokenizer.pad_token_id
    args=SimpleNamespace(mode='stripv6',lora_rank=32,lora_alpha=64,num_experts=8,topk=2,target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj'],adapter_path=None)
    model=rr.runtime.install(model,args); modules=[m for m in model.modules() if hasattr(m,'lora_A') and len(m.lora_A)]; assert len(modules)==216
    batch=tokenizer(dataset['train']['prompt'][:2],padding=True,truncation=True,max_length=96,return_tensors='pt').to('cuda'); batch['labels']=torch.tensor([0,1],device='cuda')
    output=model(**batch); assert torch.isfinite(output.loss); output.loss.backward()
    assert model.score.weight.grad is not None and torch.isfinite(model.score.weight.grad).all()
    for p in model.parameters(): p.grad=None
    selected=modules[0]; old=selected.base_layer; d=old.weight.shape[1]; right=torch.eye(d,device='cuda',dtype=old.weight.dtype)[:,:16]; left=old.weight@right
    selected.base_layer=FactorizedLinear(left,right,old.bias)
    with torch.no_grad(): assert torch.isfinite(model(**batch).logits).all()
    selected.base_layer=old
    save(OUT/'preflight.json',dict(state='passed',scope='Two training examples only, not a reported test result',model='Qwen/Qwen3-4B',lora_modules=216,backward=True,factorized_forward=True))
    print('Qwen3 classification, LoRA backward and factorized forward preflight passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=TASKS); p.add_argument('--prepare',action='store_true'); p.add_argument('--preflight',action='store_true'); p.add_argument('--report',action='store_true'); a=p.parse_args()
    torch.set_num_threads(8); OUT.mkdir(parents=True,exist_ok=True)
    if a.prepare: prepare()
    elif a.preflight: preflight()
    elif a.report: report()
    elif a.task:
        try: run_task(a.task)
        except Exception as e:
            task_state(a.task,'failed',error=str(e)); (OUT/a.task/'traceback.txt').write_text(traceback.format_exc()); raise
    else: p.error('Choose --prepare, --preflight, --report or --task')
