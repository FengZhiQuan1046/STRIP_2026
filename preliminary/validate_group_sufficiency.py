#!/usr/bin/env python3
"""Training-free, equal-information tests of conditional DEU-group fidelity and minimality."""
import argparse,csv,itertools,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from deu_circuits import MODELS,TASKS,module_map,save
from validate_graph_interpretability import get_factors
from validate_dependency_mechanisms import observe,read
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PREVIOUS=ROOT/'preliminary/results/20261208_001139_deu_dependency_mechanisms_v1'
GRAPHS=ROOT/'preliminary/results/20261207_151925_reasoning_deu_graph_adaptive'
OUT=ROOT/'preliminary/results/20261208_211721_deu_group_sufficiency_v2'
TOL=.2
MIN_SIGNAL=.01

def fresh_cases(tok,name,smoke=False):
    from types import SimpleNamespace
    from methods.stripv3.stripv3_data import get_rows, tokenize
    import re
    excluded=set()
    for path in [PREVIOUS/name/'cases.json',GRAPHS/name/'cases.json',ROOT/'preliminary/results/20261207_201758_graph_interpretability'/name/'cases.json']:
        for row in read(path): excluded.add((row['task'],row['id']))
    result=[]; rng=np.random.default_rng(912671)
    for task,length in TASKS.items():
        if smoke and task!='arcc': continue
        settings=SimpleNamespace(dataset_name=task,train_file=str(ROOT/'data/stripv3'/task/'train.jsonl'),validation_file=str(ROOT/'data/stripv3'/task/'eval.jsonl'))
        for role in ('fit','eval'):
            pool=[]
            for row in get_rows(settings,role):
                labels=['yes','no'] if task=='boolq' else list(dict.fromkeys(re.findall(r'^([A-E]):',row['prompt'],re.M)))
                if (task,row['id']) not in excluded and row['response'].strip() in labels and len(labels)>=2: pool.append((row,labels))
            n=(6 if role=='fit' else 4) if smoke else (24 if role=='fit' else 16)
            picks=rng.choice(len(pool),n,replace=False)
            encoded=tokenize([pool[i][0] for i in picks],tok,length,32)
            for j,(i,e) in enumerate(zip(picks,encoded)):
                row,labels=pool[i]; options=[tok.encode(label,add_special_tokens=False) for label in labels]
                if any(len(x)!=1 for x in options): raise ValueError(labels)
                split=('calibration' if j<(4 if smoke else 16) else 'validation') if role=='fit' else 'test'
                result.append(dict(**row,task=task,split=split,target=labels.index(row['response'].strip()),option_ids=[x[0] for x in options],input_ids=e['input_ids'][:e['prompt_length']].tolist()))
    assert len({(c['task'],c['id']) for c in result})==len(result)
    return result

def construct_pools(name,smoke=False):
    motifs=read(PREVIOUS/name/'motifs.json')
    if smoke: motifs=[next(m for m in motifs if m['task']=='arcc')]
    meta=read(GRAPHS/name/'metadata.json'); spectra={}; tasks=read(GRAPHS/name/'tasks.json')
    def singular(node):
        layer,site,_=node; key=layer,site
        if key not in spectra:
            path=ROOT/Path(meta['source'])/'screen'/f'{layer:02d}_{site}.npz'
            with np.load(npz_path(path)) as a: spectra[key]=a['singular_values'].copy()
        return spectra[key]
    def matched(anchor,excluded):
        values=singular(anchor); ref=float(values[anchor[2]])
        distance=np.abs(np.log(np.maximum(values,1e-12))-np.log(max(ref,1e-12)))
        for i in np.argsort(distance,kind='stable'):
            node=(*anchor[:2],int(i))
            if node not in excluded: return node,dict(anchor=anchor,singular_value=float(values[i]),anchor_singular_value=ref,log_distance=float(distance[i]))
        raise RuntimeError('No matched direction available')
    for m in motifs:
        original=[tuple(n) for n in m['parents']]; pool=original.copy(); excluded={tuple(n) for n in tasks[m['task']]['task_graph']['nodes']}; excluded.update(original)
        matches=[]
        for i in range(2):
            node,info=matched(original[i%len(original)],excluded); pool.append(node); excluded.add(node); matches.append(info)
        targets=[tuple(n) for n in m['targets']]; monitor=[]; monitor_matches=[]; excluded.update(targets)
        for anchor in targets:
            for _ in range(2):
                node,info=matched(anchor,excluded); excluded.add(node); monitor.append(node); monitor_matches.append(info)
        m.update(original_count=len(original),pool=pool,monitors=monitor,extra_parent_matches=matches,monitor_matches=monitor_matches)
    return motifs

def design(p): return np.array([[(mask>>i)&1 for i in range(p)] for mask in range(1<<p)],float)
def members(mask,p): return [i for i in range(p) if mask&(1<<i)]
def proper_subsets(mask):
    result=[]; sub=(mask-1)&mask
    while sub:
        result.append(sub); sub=(sub-1)&mask
    return result

def arrays(last,margin,p,t,cal):
    targets=last[:,:,p:p+t].astype(float); other=last[:,:,p+t:].astype(float)
    trms=np.sqrt((targets[0,cal]**2).mean(0)).clip(1e-4); orms=np.sqrt((other[0,cal]**2).mean(0)).clip(1e-4)
    targets/=trms; other/=orms
    full=len(last)-1; complement=full-np.arange(len(last))
    reference=((targets[full]-targets[0])**2).mean(1)
    s=((targets[complement]-targets[0])**2).mean(2)
    n=((targets-targets[full])**2).mean(2)
    sn=((other[complement]-other[full])**2).mean(2)
    nn=((other-other[0])**2).mean(2)
    ms=(margin[complement]-margin[0])**2; mn=(margin-margin[full])**2; mref=(margin[full]-margin[0])**2
    return dict(s=s,n=n,side_s=sn,side_n=nn,reference=reference,margin_s=ms,margin_n=mn,margin_reference=mref),trms,orms

def summarize(a,ids,boot=False):
    if not boot: ids=np.asarray(ids)[None,:]
    denom=a['reference'][ids].mean(-1).clip(1e-16)
    values={}
    for key in ('s','n'):
        values[key]=np.sqrt(a[key][:,ids].mean(-1)/denom[None,:])
    for key in ('side_s','side_n'): values[key]=np.sqrt(a[key][:,ids].mean(-1))
    values['joint']=np.maximum(values['s'],values['n']); values['side']=np.maximum(values['side_s'],values['side_n'])
    md=a['margin_reference'][ids].mean(-1).clip(1e-16)
    for key in ('margin_s','margin_n'): values[key]=np.sqrt(a[key][:,ids].mean(-1)/md[None,:])
    values['signal']=np.sqrt(denom)
    return values if boot else {k:v[:,0] if k!='signal' else float(v[0]) for k,v in values.items()}

def select(scores,candidates):
    # Feasibility first. Within feasible groups: fewer monitored effects, then target error.
    def rank(mask):
        good=scores['joint'][mask]<=TOL
        return (not good,float(scores['side'][mask]) if good else float(scores['joint'][mask]),float(scores['joint'][mask]),mask)
    return min(candidates,key=rank)

def analyze(m,cases,last,margin):
    p=len(m['pool']); t=len(m['targets']); full=(1<<p)-1; original=(1<<m['original_count'])-1
    cal=np.array([c['split']=='calibration' for c in cases]); val=np.array([c['split']=='validation' for c in cases]); test=np.array([c['split']=='test' for c in cases])
    a,trms,orms=arrays(last,margin,p,t,cal); scores={name:summarize(a,np.flatnonzero(mask)) for name,mask in [('calibration',cal),('validation',val),('test',test)]}
    discovery=scores['calibration']; possible=[mask for mask in range(1,full+1) if mask&~original==0]
    feasible=[mask for mask in possible if discovery['joint'][mask]<=TOL]
    if feasible:
        size=min(mask.bit_count() for mask in feasible); chosen=select(discovery,[mask for mask in feasible if mask.bit_count()==size])
    else: chosen=original
    k=chosen.bit_count(); samek=[mask for mask in range(1,full+1) if mask.bit_count()==k]
    ranked=sorted(range(p),key=lambda i:(discovery['joint'][1<<i],discovery['side'][1<<i],i)); top=sum(1<<i for i in ranked[:k])
    greedy=0
    for _ in range(k): greedy=select(discovery,[greedy|(1<<i) for i in range(p) if not greedy&(1<<i)])
    methods=dict(graph_minimal=chosen,original_graph=original,all_pool=full,best_single=select(discovery,[1<<i for i in range(p)]),
                 singleton_ranking_same_k=top,greedy_same_k=greedy,unrestricted_same_k=select(discovery,samek))
    for seed in range(5): methods[f'random_same_k_{seed}']=int(np.random.default_rng(7101+seed).choice(samek))
    methods['validation_best_random_same_k']=select(scores['validation'],[methods[f'random_same_k_{seed}'] for seed in range(5)])
    ids=np.flatnonzero(test); draws=np.random.default_rng(771).choice(ids,(2000,len(ids)),replace=True); boots=summarize(a,draws,boot=True)
    reference_ok=scores['calibration']['signal']>=MIN_SIGNAL and scores['test']['signal']>=MIN_SIGNAL
    rows=[]
    for method,mask in methods.items():
        row=dict(method=method,mask=int(mask),size=mask.bit_count(),members=[m['pool'][i] for i in members(mask,p)],same_size_as_graph_minimal=mask.bit_count()==k,
            target_reference_ok=reference_ok,calibration_feasible=bool(discovery['joint'][mask]<=TOL),scores={})
        for split,ss in scores.items(): row['scores'][split]={key:float(ss[key][mask]) for key in ('s','n','joint','side_s','side_n','side','margin_s','margin_n')}
        row['intervals']={key:np.quantile(boots[key][mask],[.025,.975]).tolist() for key in ('s','n','joint','side','margin_s','margin_n')}
        row['joint_equivalence_supported']=bool(reference_ok and row['intervals']['joint'][1]<=TOL)
        subs=proper_subsets(mask)
        row['proper_subset_count']=len(subs)
        row['minimum_proper_subset_joint_error']=float(min(scores['test']['joint'][s] for s in subs)) if subs else None
        row['proper_subset_min_error_ci95']=np.quantile(boots['joint'][subs].min(0),[.025,.975]).tolist() if subs else None
        row['no_smaller_sufficient_necessary_subset_supported']=bool(reference_ok and subs and row['proper_subset_min_error_ci95'][0]>TOL)
        row['minimum_proper_subset_sufficiency_error']=float(min(scores['test']['s'][s] for s in subs)) if subs else None
        row['proper_subset_min_sufficiency_ci95']=np.quantile(boots['s'][subs].min(0),[.025,.975]).tolist() if subs else None
        row['no_smaller_sufficient_subset_supported']=bool(reference_ok and subs and row['proper_subset_min_sufficiency_ci95'][0]>TOL)
        row['loo']=[]
        for i in members(mask,p):
            reduced=mask^(1<<i); delta=boots['joint'][reduced]-boots['joint'][mask]
            row['loo'].append(dict(removed=m['pool'][i],reduced_mask=reduced,joint_error=float(scores['test']['joint'][reduced]),error_increase_ci95=np.quantile(delta,[.025,.975]).tolist()))
        row['paired_vs_graph_minimal']=dict(
            joint_error_advantage=float(scores['test']['joint'][mask]-scores['test']['joint'][chosen]),
            joint_error_advantage_ci95=np.quantile(boots['joint'][mask]-boots['joint'][chosen],[.025,.975]).tolist(),
            collateral_advantage=float(scores['test']['side'][mask]-scores['test']['side'][chosen]),
            collateral_advantage_ci95=np.quantile(boots['side'][mask]-boots['side'][chosen],[.025,.975]).tolist())
        rows.append(row)
    chosenrow=rows[0]
    for row in rows:
        row['collateral_comparison_target_equivalent']=bool(chosenrow['joint_equivalence_supported'] and row['joint_equivalence_supported'])
    poolrow=next(r for r in rows if r['method']=='all_pool')
    # Measured specificity requires both groups to preserve the target within the same tolerance.
    chosenrow['specificity_vs_pool_supported']=bool(chosenrow['joint_equivalence_supported'] and poolrow['joint_equivalence_supported'] and poolrow['paired_vs_graph_minimal']['collateral_advantage_ci95'][0]>0)
    chosenrow['multi_direction_minimal_specific_evidence']=bool(k>=2 and chosenrow['joint_equivalence_supported'] and chosenrow['no_smaller_sufficient_subset_supported'] and chosenrow['specificity_vs_pool_supported'])
    subsetrows=[]
    for mask in range(full+1):
        subsetrows.append(dict(mask=mask,size=mask.bit_count(),scores={split:{key:float(ss[key][mask]) for key in ('s','n','joint','side')} for split,ss in scores.items()},test_joint_ci95=np.quantile(boots['joint'][mask],[.025,.975]).tolist()))
    # No fitted rule: compare same-group exact response to its measured single-source sum.
    dt=(last[:,:,p:p+t]-last[0:1,:,p:p+t])/trms[None,None,:]
    additive=sum(dt[1<<i] for i in members(chosen,p)); actual=dt[chosen]
    additive_error=float(np.sqrt(np.mean((additive[test]-actual[test])**2)))
    signal=float(np.sqrt(np.mean(actual[test]**2)))
    return dict(motif=m,methods=rows,subset_metrics=subsetrows,reference_signal={split:float(ss['signal']) for split,ss in scores.items()},
                calibration_selection_found=bool(feasible),tolerance=TOL,min_signal=MIN_SIGNAL,target_training_rms=trms.tolist(),monitor_training_rms=orms.tolist(),
                case_ids=[c['id'] for c in cases],test_case_ids=[c['id'] for c in np.array(cases,dtype=object)[test]],
                same_group_additivity=dict(rmse=additive_error,response_rms=signal,relative_rmse=additive_error/signal if signal>1e-8 else None)),boots

@torch.inference_mode()
def run(name,smoke=False):
    out=OUT/('smoke' if smoke else name); out.mkdir(parents=True,exist_ok=True)
    motifs=construct_pools(name,smoke); meta=read(GRAPHS/name/'metadata.json'); cache=ROOT.parent/'cache'
    tok=AutoTokenizer.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=cache,local_files_only=True)
    cases=fresh_cases(tok,name,smoke); save(out/'cases.json',cases); save(out/'motifs.json',motifs)
    save(out/'metadata.json',dict(model='Qwen/'+name,revision=meta['revision'],training_free=True,motifs=len(motifs),bootstrap=2000,tolerance=TOL,min_signal=MIN_SIGNAL,
         scope='Conditional local-pool sufficiency/necessity, exhaustive subset minimality and monitored collateral; not global semantic absence',device='physical GPU1'))
    model=AutoModelForCausalLM.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=cache,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval(); model.requires_grad_(False)
    modules=module_map(model,('up_proj','down_proj')); nodes=sorted({tuple(n) for m in motifs for n in m['pool']+m['targets']+m['monitors']})
    factors=get_factors(modules,nodes,model.device); results=[]
    for mi,m in enumerate(motifs):
        path=out/m['key']; path.mkdir(exist_ok=True); rawpath=npz_path(path/'interventions.npz')
        local=[c for c in cases if c['task']==m['task']]; parents=[tuple(n) for n in m['pool']]; targets=[tuple(n) for n in m['targets']+m['monitors']]
        masks=design(len(parents)); lasts=[]; means=[]; margins=[]; correct=[]
        if rawpath.exists():
            with np.load(rawpath) as z: last=z['last']; mean=z['context_mean']; margin=z['margin']; accuracy=z['correct']
        else:
            for i,mask in enumerate(masks):
                last,mean,margin,accuracy=observe(model,modules,factors,local,parents,targets,mask)
                lasts.append(last); means.append(mean); margins.append(margin); correct.append(accuracy)
                save(out/'status.json',dict(state='measuring',motif=mi+1,total=len(motifs),key=m['key'],subset=i+1,subsets=len(masks)))
            last=np.array(lasts); mean=np.array(means); margin=np.array(margins); accuracy=np.array(correct)
            np.savez_compressed(rawpath,last=last,context_mean=mean,margin=margin,correct=accuracy)
        result,boots=analyze(m,local,last,margin)
        result['output_reference_rms']=float(np.sqrt(np.mean((margin[-1,[c['split']=='test' for c in local]]-margin[0,[c['split']=='test' for c in local]])**2)))
        result['clean_accuracy']={split:float(accuracy[0,[c['split']==split for c in local]].mean()) for split in ('calibration','validation','test')}
        ids=np.array([c['split']=='test' for c in local])
        for entry in result['methods']:
            group=entry['mask']; complement=len(masks)-1-group
            entry['output_behaviour']=dict(clean_accuracy=float(accuracy[0,ids].mean()),ablate_group_accuracy=float(accuracy[group,ids].mean()),restore_group_accuracy=float(accuracy[complement,ids].mean()),pool_ablation_accuracy=float(accuracy[-1,ids].mean()),mean_ablation_margin_drop=float((margin[0,ids]-margin[group,ids]).mean()))
            entry['output_joint_equivalence_supported']=bool(result['output_reference_rms']>=.1 and max(entry['intervals']['margin_s'][1],entry['intervals']['margin_n'][1])<=TOL)
        save(path/'result.json',result); save(path/'axes.json',dict(case_ids=[c['id'] for c in local],pool=parents,target_count=len(m['targets']),targets=targets,
             ablation_masks=masks.tolist(),mask_index='Binary bit i identifies whether pool member i is removed; group restoration uses bitwise complement.'))
        write_explanation(path,result)
        np.savez_compressed(npz_path(path/'bootstrap.npz'),**boots)
        results.append(result); save(out/'summary.json',results)
        print(name,m['key'],'complete',len(results),'/',len(motifs),flush=True); report()
    save(out/'status.json',dict(state='complete',motifs=len(motifs)))
    if smoke:
        for r in results:
            full=next(a for a in r['methods'] if a['method']=='all_pool')
            assert full['scores']['test']['joint']<1e-8
            assert all(a['size']==r['methods'][0]['size'] for a in r['methods'] if 'same_k' in a['method'])
        print('GPU exhaustive sufficiency/necessity smoke test passed',flush=True)
    report()

def write_explanation(path,r):
    g=r['methods'][0]
    lines=['# Conditional group sufficiency and necessity','',f"Motif: `{r['motif']['key']}`",'',
      'All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.','',
      f"Selected group: {g['members']}",f"Calibration found a compact feasible group: {r['calibration_selection_found']}",'',
      '| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |','|---|---:|---:|---:|---:|---|']
    for a in r['methods']:
        s=a['scores']['test']; lines.append(f"| {a['method']} | {a['size']} | {s['s']:.4f} | {s['n']:.4f} | {s['side']:.4f} | {a['intervals']['joint']} |")
    lines+=['','## Minimality audit','',f"Proper nonempty subsets checked: {g['proper_subset_count']}",f"Smallest proper-subset joint error, with interval: {g['minimum_proper_subset_joint_error']}, {g['proper_subset_min_error_ci95']}",
      f"Held-out joint sufficiency/necessity supported: {g['joint_equivalence_supported']}",f"No proper subset meets BOTH tolerances, supported: {g['no_smaller_sufficient_necessary_subset_supported']}",
      f"No proper subset is sufficient by itself, supported: {g['no_smaller_sufficient_subset_supported']}",
      f"Best proper-subset sufficiency error and interval: {g['minimum_proper_subset_sufficiency_error']}, {g['proper_subset_min_sufficiency_ci95']}",
      f"Lower measured collateral than the full pool at adequate target fidelity: {g['specificity_vs_pool_supported']}",'',
      'These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.']
    (path/'explanation.md').write_text('\n'.join(lines))

def report():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=['# Equal-information tests of multi-direction group sufficiency, necessity and specificity','',
      '[Updated: separate Up/Down and shallow/middle/deep bar charts](output_by_module_depth.md).','',
      '## What this experiment can establish','',
      'This is a training-free replacement for the unequal-information group-versus-single predictor comparison. Every method accesses the same exhaustive calibration intervention table. Same-k controls intervene on exactly as many candidate directions. No regression or SAE is trained. The test asks whether a small group captures a specified local response, whether every smaller subgroup fails, and whether the group transmits fewer monitored side responses. It does not promise a positive result.','',
      '## Definitions','',
      'U is a local source pool: the old dependency motif\'s 3–4 parent directions plus two log-singular-value-matched directions outside the original task graph. G is a subset. Z is the original motif\'s next-layer detector vector; O contains two matched nonmember monitor directions per target. All-position source ablations use the original model. Attention, gates and directions outside U remain active.','',
      r'$$S_{err}(G)=\frac{\|Z_{-(U\setminus G)}-Z\|_{RMS}}{\|Z_{-U}-Z\|_{RMS}},\quad N_{err}(G)=\frac{\|Z_{-G}-Z_{-U}\|_{RMS}}{\|Z_{-U}-Z\|_{RMS}}.$$','',
      'Both errors should be small. S measures recovery when only G remains active within U. N measures whether removing G accounts for the full pool\'s target disruption, including direction and magnitude; a large arbitrary disruption does not count as success. This is conditional local-pool sufficiency and intervention-effect necessity, not a claim that G alone can run the model or uniquely encodes a human concept. Z coordinates are divided by clean calibration RMS before computing the norm.','',
      r'$$C(G)=\max\left(\|O_{-G}-O\|_{RMS},\ \|O_{-(U\setminus G)}-O_{-U}\|_{RMS}\right).$$','',
      'C records monitored collateral of removal and non-target transmission during restoration, in clean-monitor RMS units. Lower C means less influence on these particular monitors. Nonmember monitors are not known unrelated semantic concepts; low C cannot certify absence of all extra features.','',
      '## Fixed protocol and safeguards','',
      '- Three Qwen3 checkpoints (4B, 8B, 14B; existing proxy for requested 13B), eight reasoning datasets, 48 previously discovery-selected local motifs per checkpoint. No motifs are chosen by the new test outcomes.','- New prompts use the run_reasoning stripv3 loader; exclude original graph discovery, earlier graph interpretability and the preceding mechanism experiment\'s cases. Per task: 16 calibration, 8 validation and 16 test examples. The validation split verifies results; only the best-of-five random control uses validation selection, and this is explicitly labeled.','- Enumerate every subset of the 5–6 candidate source directions (32–64 masks). All methods share this table and therefore receive equal experimental information. Complementary masks implement restoration conditions directly. Zero ablation is the clean baseline; full-pool ablation defines the target response.','- Set error tolerance to 0.20 before new test measurements, with sensitivity at 0.10 and 0.30. Require reference effect RMS at least 0.01 on calibration and test; otherwise ratios are treated as weak-reference diagnostics, not success. These are proposed operational thresholds, not thresholds supplied by NaNA.','- graph_minimal searches every nonempty subset of the original graph parents on calibration, chooses the smallest group satisfying both error tolerances, and then minimizes measured collateral within that size. If none is feasible, retain the original group and mark failure. A one-direction result is permitted and does not support a multidimensional claim.','- Same-size controls: singleton-effect ranking, combination-aware greedy selection, unrestricted exhaustive selection within U, five seeded random groups and the validation-best of those random groups. Original group, best single and full pool are descriptive size-changing references, never evidence based merely on having more dimensions.','- On held-out inputs compute paired bootstrap intervals (2,000 prompt resamples). Joint equivalence requires the upper 97.5th percentile of max(S_error,N_error) to be <=0.20. Minimality checks ALL nonempty proper subsets, not only leave-one-out: the lower 2.5th percentile of their minimum joint error must exceed 0.20. We additionally test the minimum proper-subset SUFFICIENCY error alone. This is essential: two redundant alternative paths can be necessary as a joint cut set even though either path is sufficient, which does not justify claiming that both directions are needed to represent the feature. Leave-one-out degradation is also retained. Intervals are exploratory percentile-bootstrap intervals, without adjustment across motifs or models.','- A minimal-specific multi-direction candidate must have at least two members, pass held-out equivalence, reject every proper subset on SUFFICIENCY ALONE within the pool at the tolerance, and have less monitored collateral than the full-pool reference with a positive paired interval. This controls against merely taking more directions, but is still not a universal semantic-interpretability certificate.','- Answer-margin versions of both errors and clean task accuracy are reported separately; output-level support requires full-pool answer-margin disruption RMS >=0.1 and both error upper intervals <=0.20; downstream-only success is not output-level sufficiency or necessity. Full-pool ablation may affect several computations at once. Non-target monitoring and local reference choice limit interpretation.','- All subset outcomes, exact memberships, complement masks, singular-value matches, bootstrap values and raw output margins are retained. Central NPZ storage is ignored; figures, CSV and JSON remain visible.','',
      '## Results','']
    for name in MODELS:
        out=OUT/name; state=read(out/'status.json') if (out/'status.json').exists() else {'state':'queued'}
        lines += [f'### {name}','',f'Status: `{state}`','']
        if not (out/'summary.json').exists(): continue
        rows=read(out/'summary.json'); g=[r['methods'][0] for r in rows]; ids=np.arange(len(rows)); save(out/'figure_axes.json',dict(enumerate(r['motif']['key'] for r in rows)))
        eq=sum(a['joint_equivalence_supported'] for a in g); minimal=sum(a['multi_direction_minimal_specific_evidence'] for a in g)
        lines += [f'Completed {len(rows)} motifs. Held-out local sufficiency + necessity: **{eq}/{len(rows)}**. At least two directions + exhaustive minimality + reduced monitored collateral: **{minimal}/{len(rows)}**. These are exploratory, scope-limited counts.','']
        fig,axes=plt.subplots(2,2,figsize=(15,10))
        styles=[('graph_minimal','o'),('singleton_ranking_same_k','s'),('greedy_same_k','^'),('unrestricted_same_k','x'),('validation_best_random_same_k','.')]
        for method,marker in styles:
            a=[next(a for a in r['methods'] if a['method']==method) for r in rows]
            axes[0,0].scatter([x['scores']['test']['s'] for x in a],[x['scores']['test']['n'] for x in a],label=method,marker=marker,alpha=.65,s=28)
        axes[0,0].axvline(TOL,color='gray',ls=':'); axes[0,0].axhline(TOL,color='gray',ls=':'); axes[0,0].legend(fontsize=7)
        axes[0,0].set(xlabel='Held-out sufficiency error (lower is better)',ylabel='Held-out necessity coverage error (lower is better)',title='Equal-information, same-size group comparisons')
        for i,a in enumerate(g):
            point=a['scores']['test']['joint']; lo,hi=a['intervals']['joint']; axes[0,1].errorbar(i,point,yerr=[[max(0,point-lo)],[max(0,hi-point)]],fmt='o',color='tab:blue',markersize=3)
            if a['proper_subset_min_error_ci95'] is not None:
                point=a['minimum_proper_subset_sufficiency_error']; lo,hi=a['proper_subset_min_sufficiency_ci95']; axes[0,1].errorbar(i,point,yerr=[[max(0,point-lo)],[max(0,hi-point)]],fmt='x',color='tab:orange')
        axes[0,1].axhline(TOL,color='gray',ls=':'); axes[0,1].set(xlabel='Motif index',ylabel='Normalized target error (lower is better)',title='Blue: group joint error; orange: best subset sufficiency')
        for method,marker in [('graph_minimal','o'),('all_pool','s'),('singleton_ranking_same_k','^')]:
            a=[next(a for a in r['methods'] if a['method']==method) for r in rows]
            axes[1,0].plot(ids,[x['scores']['test']['side'] for x in a],marker=marker,label=method)
        axes[1,0].legend(fontsize=8); axes[1,0].set(xlabel='Motif index',ylabel='Monitored collateral (clean-monitor RMS units)',title='Influence on unselected downstream directions')
        axes[1,1].plot(ids,[a['size'] for a in g],'o-',label='Selected group size')
        axes[1,1].plot(ids,[r['motif']['original_count'] for r in rows],'s:',label='Original graph size'); axes[1,1].legend(fontsize=8)
        axes[1,1].set(xlabel='Motif index',ylabel='Number of source directions',title='Parsimony without forcing multiple directions')
        axes[0,0].set_xlim(left=0); axes[0,0].set_ylim(bottom=0)
        axes[0,1].set_ylim(bottom=0); axes[1,0].set_ylim(bottom=0)
        axes[1,1].set_ylim(0,max(len(r['motif']['pool']) for r in rows)+1)
        for ax in (axes[0,1],axes[1,0],axes[1,1]):
            ax.set_xlim(-.5,len(rows)-.5); ax.set_xticks(range(0,len(rows),max(1,(len(rows)+11)//12)))
        fig.suptitle(name+' — conditional sufficiency, necessity, minimality and monitored specificity')
        add_reading_guide(fig,['Every motif uses one fixed candidate pool, the same calibration intervention table and fresh held-out prompts; IDs are in figure_axes.json.',
            'Upper left: each point is one group. X is failure to recover the clean target; Y is failure to reproduce full-pool target disruption.',
            'Both target errors should be below the dotted 0.20 lines. Same-size controls use the selected group member count for each motif.',
            'Upper right: blue is selected-group joint error; orange is the smallest SUFFICIENCY error among ALL nonempty proper subsets.',
            'Bars are prompt-bootstrap 95% intervals. Strong minimality needs blue below and orange above the tolerance; no orange point for a singleton.',
            'Lower left: smaller values mean less measured influence on monitor directions; this is not proof of absence of unrelated semantic features.',
            'Lower right: selected versus original member count. A one-member selection provides no evidence that several directions are needed.'])
        fig.savefig(out/'sufficiency_necessity_minimality.png',dpi=160); plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        controls=['singleton_ranking_same_k','greedy_same_k','unrestricted_same_k','validation_best_random_same_k']
        for mi,method in enumerate(controls):
            color=plt.get_cmap('tab10')(mi)
            for i,r in enumerate(rows):
                control=next(a for a in r['methods'] if a['method']==method)
                entry=control['paired_vs_graph_minimal']
                for col,key in enumerate(['joint_error_advantage','collateral_advantage']):
                    if col==1 and not control.get('collateral_comparison_target_equivalent',False): continue
                    y=entry[key]; lo,hi=entry[key+'_ci95']
                    axes[col].errorbar(i+(mi-1.5)*.13,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt='o',markersize=3,color=color,label=method if method not in axes[col].get_legend_handles_labels()[1] else None)
        for ax in axes:
            ax.axhline(0,color='gray',ls=':'); ax.set_xlabel('Motif index (figure_axes.json)')
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7)
        axes[0].set(title='Equal-size target fidelity comparison',ylabel='Control joint error minus selected-group joint error')
        axes[1].set(title='Equal-size measured collateral comparison',ylabel='Control collateral minus selected-group collateral')
        add_reading_guide(fig,['Every colored comparison uses the SAME number of source directions and the SAME available intervention table as the selected group.',
            'Left: positive values mean lower target error for the selected group. Right: positive values mean less measured collateral for that group.',
            'singleton_ranking_same_k ranks individual effects; greedy_same_k chooses the next member by actual combination outcomes.',
            'unrestricted_same_k searches every same-size subset of the candidate pool; validation_best_random_same_k selects the best of five random groups.',
            'Bars show paired prompt-bootstrap 95% intervals; the dotted line is zero difference. Positive intervals are exploratory, unadjusted comparisons.',
            'Right-panel points are shown ONLY when BOTH groups pass held-out target equivalence; absent points are not evidence of specificity.'])
        fig.savefig(out/'equal_size_paired_comparisons.png',dpi=160); plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        for key,marker in [('margin_s','o'),('margin_n','s')]:
            points=[a['scores']['test'][key] for a in g]
            axes[0].plot(ids,points,marker=marker,label=key)
        axes[0].axhline(TOL,color='gray',ls=':'); axes[0].legend(fontsize=8)
        axes[0].set(xlabel='Motif index',ylabel='Answer-margin error relative to full-pool disruption',title='Output-level sufficiency and necessity (separate test)')
        for key,marker in [('clean_accuracy','o'),('ablate_group_accuracy','x'),('restore_group_accuracy','s')]:
            axes[1].plot(ids,[a.get('output_behaviour',{}).get(key,np.nan) for a in g],marker=marker,label=key)
        axes[1].legend(fontsize=8); axes[1].set(xlabel='Motif index',ylabel='Held-out answer-option accuracy',ylim=(0,1),title='Actual model behavior, without a fitted predictor')
        add_reading_guide(fig,['Left x identifies motifs; y measures answer-margin fidelity, not downstream coefficient fidelity. Lower is better.',
            'margin_s: error after retaining only the group inside the pool. margin_n: error when group ablation should match full-pool disruption.',
            'The dotted line is 0.20. Output-level support also requires full-pool margin disruption RMS >= 0.1; weak references are not success.',
            'Right: clean_accuracy is the original model; ablate_group_accuracy removes the group; restore_group_accuracy removes the pool except the group.',
            'All right-panel values use the same held-out prompts. Preserving an incorrect answer is functional fidelity, not evidence of task competence.'])
        fig.savefig(out/'output_sufficiency_necessity.png',dpi=160); plt.close(fig)
        from plot_group_output_by_module_depth import plot_model, write_index
        plot_model(name, rows, out)
        write_index(OUT)
        flat=[]
        for r in rows:
            for a in r['methods']:
                s=a['scores']['test']; flat.append(dict(motif=r['motif']['key'],method=a['method'],size=a['size'],**s,joint_ci_low=a['intervals']['joint'][0],joint_ci_high=a['intervals']['joint'][1],equivalence=a['joint_equivalence_supported'],output_equivalence=a.get('output_joint_equivalence_supported',False)))
        with (out/'metrics.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
        sensitivity={str(tol):sum(a['target_reference_ok'] and a['intervals']['joint'][1]<=tol for a in g) for tol in (.1,.2,.3)}
        lines += [f'Fixed-group held-out equivalence counts at tolerances 0.10 / 0.20 / 0.30: `{sensitivity}`. Groups are not reselected on test.', '',
          f'![Sufficiency, necessity and minimality]({name}/sufficiency_necessity_minimality.png)', '', f'![Equal-size paired controls]({name}/equal_size_paired_comparisons.png)', '', f'![Actual output-level validation]({name}/output_sufficiency_necessity.png)','',f'[All metrics]({name}/metrics.csv) · [Exact subset audits]({name}/summary.json)','',
          '| Motif | Selected size | S error | N error | Joint 95% interval | Multi-direction minimal-specific evidence |','|---|---:|---:|---:|---|---|']
        for r,a in zip(rows,g):
            key=r['motif']['key']; ss=a['scores']['test']; lines.append(f"| [{key}]({name}/{key}/explanation.md) | {a['size']} | {ss['s']:.3f} | {ss['n']:.3f} | {a['intervals']['joint']} | {a['multi_direction_minimal_specific_evidence']} |")
        lines += ['']
    (OUT/'report.md').write_text('\n'.join(lines))

def self_test():
    # Two indispensable target directions and one pure nuisance direction, with no fitted model.
    masks=design(3); n=20; rng=np.random.default_rng(8); signal=1+rng.random(n)
    last=np.zeros((8,n,5),np.float32)
    last[:,:,3]=4+(2-masks[:,0,None]-masks[:,1,None])*signal
    last[:,:,4]=5+(1-masks[:,2,None])*signal
    margin=last[:,:,3].copy(); m=dict(pool=[(0,'up_proj',i) for i in range(3)],targets=[(1,'down_proj',0)],original_count=3,monitors=[(1,'down_proj',1)])
    cases=[dict(id=str(i),split='calibration' if i<10 else ('validation' if i<14 else 'test')) for i in range(n)]
    result,_=analyze(m,cases,last,margin); g=result['methods'][0]
    assert g['mask']==3 and g['size']==2
    assert g['multi_direction_minimal_specific_evidence']
    assert g['scores']['test']['joint']<1e-6
    assert all(x['size']==2 for x in result['methods'] if 'same_k' in x['method'])
    redundant=last.copy()
    redundant[:,:,3]=4+(1-masks[:,0,None]*masks[:,1,None])*signal
    alt,_=analyze(m,cases,redundant,redundant[:,:,3])
    assert alt['methods'][0]['size']==2
    assert not alt['methods'][0]['no_smaller_sufficient_subset_supported']
    assert not alt['methods'][0]['multi_direction_minimal_specific_evidence']
    single=last.copy(); single[:,:,3]=4+(1-masks[:,0,None])*signal
    one,_=analyze(m,cases,single,single[:,:,3]); assert one['methods'][0]['size']==1
    weak=last.copy(); weak[:,:,3]=4
    zero,_=analyze(m,cases,weak,weak[:,:,3]); assert not zero['methods'][0]['joint_equivalence_supported']
    print('Synthetic indispensable pair / irrelevant direction / redundant paths / singleton / weak-reference / equal-size controls checks passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--model',choices=MODELS); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--report',action='store_true'); parser.add_argument('--self-test',action='store_true'); args=parser.parse_args(); torch.set_num_threads(8)
    if args.self_test: self_test()
    elif args.report: report()
    else: run(args.model,args.smoke)
