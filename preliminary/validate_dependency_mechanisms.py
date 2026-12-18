#!/usr/bin/env python3
"""Interventional, held-out validation of small many-to-many DEU mechanisms."""
import argparse,csv,itertools,json,sys
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from deu_circuits import MODELS,TASKS,module_map,batch_inputs,forward,save
from validate_graph_interpretability import get_factors
from methods.stripv3.stripv3_data import get_rows, tokenize
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SOURCE=ROOT/'preliminary/results/20261207_151925_reasoning_deu_graph_adaptive'
OUT=ROOT/'preliminary/results/20261208_001139_deu_dependency_mechanisms_v1'
METHODS=['dependency_pair','dependency_additive','independent_additive','dense_pair','best_single','shuffled_0','shuffled_1','shuffled_2']

def read(path): return json.loads(path.read_text())

def motifs_for(name):
    data=read(SOURCE/name/'tasks.json'); layers=read(SOURCE/name/'metadata.json')['layers']; motifs=[]
    for task,item in data.items():
        edges=item['selected_edges']; groups=defaultdict(list)
        for e in edges: groups[tuple(e['target'])].append(e)
        for site in ('up_proj','down_proj'):
            for band in range(3):
                options=[(target,es) for target,es in groups.items() if target[1]==site and min(2,3*target[0]//layers)==band and len(es)>=2]
                if not options: continue
                target,es=max(options,key=lambda a:(sum(e['calibration_strength'] for e in a[1]),a[0]))
                nearby=[(t,ee) for t,ee in groups.items() if t[0]==target[0]]
                # Target and neighbors are chosen by discovery calibration strengths only.
                nearby=sorted(nearby,key=lambda a:(a[0]!=target,-sum(e['calibration_strength'] for e in a[1]),a[0]))[:3]
                strength=defaultdict(float)
                for t,ee in nearby:
                    for e in ee: strength[tuple(e['source'])]+=e['calibration_strength']
                anchor=sorted(es,key=lambda e:-e['calibration_strength'])[:2]
                parents=list(dict.fromkeys(tuple(e['source']) for e in anchor))
                parents += [n for n in sorted(strength,key=lambda n:(-strength[n],n)) if n not in parents][:4-len(parents)]
                if len(parents)<3: continue
                targets=[t for t,ee in nearby]; adjacency=np.array([[any(tuple(e['source'])==p for e in ee) for p in parents] for t,ee in nearby],int)
                motifs.append(dict(key=f'{task}_{site}_band{band}_L{target[0]}',task=task,band=band,parents=parents,targets=targets,adjacency=adjacency.tolist(),
                    discovery_strengths=[strength[p] for p in parents],source_layer=parents[0][0],target_layer=target[0],
                    omitted_incoming_edges=sum(tuple(e['source']) not in parents for t,ee in nearby for e in ee)))
    return motifs

def new_cases(tok,name,smoke=False):
    excluded=set()
    for path in [SOURCE/name/'cases.json',ROOT/'preliminary/results/20261207_201758_graph_interpretability'/name/'cases.json']:
        for c in read(path): excluded.add((c['task'],c['id']))
    import re
    rng=np.random.default_rng(81631); result=[]
    for task,length in TASKS.items():
        if smoke and task!='arcc': continue
        settings=SimpleNamespace(dataset_name=task,train_file=str(ROOT/'data/stripv3'/task/'train.jsonl'),validation_file=str(ROOT/'data/stripv3'/task/'eval.jsonl'))
        for role in ('fit','eval'):
            pool=[]
            for row in get_rows(settings,role):
                labels=['yes','no'] if task=='boolq' else list(dict.fromkeys(re.findall(r'^([A-E]):',row['prompt'],re.M)))
                if (task,row['id']) not in excluded and row['response'].strip() in labels and len(labels)>=2: pool.append((row,labels))
            count=(6 if role=='fit' else 4) if smoke else (24 if role=='fit' else 16)
            picks=rng.choice(len(pool),count,replace=False)
            encoded=tokenize([pool[i][0] for i in picks],tok,length,32)
            for j,(i,enc) in enumerate(zip(picks,encoded)):
                row,labels=pool[i]; ids=[tok.encode(label,add_special_tokens=False) for label in labels]
                if any(len(x)!=1 for x in ids): raise ValueError(labels)
                split=('train' if j<(4 if smoke else 16) else 'validation') if role=='fit' else 'test'
                result.append(dict(**row,task=task,split=split,input_ids=enc['input_ids'][:enc['prompt_length']].tolist(),option_ids=[x[0] for x in ids],target=labels.index(row['response'].strip())))
    assert len({(c['task'],c['id']) for c in result})==len(result)
    return result

def design(p):
    masks=[np.zeros(p)]; roles=['clean']; labels=['clean']
    for n in range(1,p+1):
        for chosen in itertools.combinations(range(p),n):
            mask=np.zeros(p); mask[list(chosen)]=1
            masks.append(mask); roles.append('fit' if n<=2 else 'composition_test'); labels.append('drop_'+'_'.join(map(str,chosen)))
    masks += [np.ones(p)*.5,np.array([1,.5,0,.5][:p])]
    roles += ['strength_test']*2; labels += ['half_all','mixed_strength']
    return np.array(masks),roles,labels

@torch.inference_mode()
def observe(model,modules,factors,cases,parents,targets,mask,restore=None):
    nodes=parents+targets; grouped=defaultdict(list)
    for i,n in enumerate(nodes): grouped[n[:2]].append((i,n))
    last=np.zeros((len(cases),len(nodes)),np.float32); mean=last.copy(); margins=[]; correct=[]; handles=[]; current={}
    for key,entries in grouped.items():
        columns=[i for i,n in entries]; right=torch.stack([factors[n][1] for i,n in entries])
        def capture(_m,inputs,right=right,columns=columns):
            z=inputs[0].float()@right.T; start=current['start']; attention=current['attention'].float()
            last[start:start+len(z),columns]=z[:,-1].cpu().numpy()
            mean[start:start+len(z),columns]=((z*attention[:,:,None]).sum(1)/attention.sum(1)[:,None]).cpu().numpy()
        handles.append(modules[key].register_forward_pre_hook(capture))
    removals=defaultdict(list)
    for n,strength in zip(parents,mask):
        if strength: removals[n[:2]].append((n,float(strength)))
    for key,entries in removals.items():
        right=torch.stack([factors[n][1] for n,s in entries]); left=torch.stack([factors[n][0]*s for n,s in entries],dim=1)
        def ablate(_m,inputs,output,right=right,left=left): return (output.float()-(inputs[0].float()@right.T)@left.T).to(output.dtype)
        handles.append(modules[key].register_forward_hook(ablate))
    if restore is not None:
        restorations=defaultdict(list)
        for i,n in enumerate(targets): restorations[n[:2]].append((i,n))
        for key,entries in restorations.items():
            right=torch.stack([factors[n][1] for i,n in entries]); left=torch.stack([factors[n][0] for i,n in entries],dim=1); columns=[i for i,n in entries]
            def patch(_m,inputs,output,right=right,left=left,columns=columns):
                z=inputs[0][:,-1].float()@right.T; start=current['start']
                clean=torch.tensor(restore[start:start+len(z),columns],device=z.device)
                changed=output.clone(); changed[:,-1]=(output[:,-1].float()+(clean-z)@left.T).to(output.dtype)
                return changed
            handles.append(modules[key].register_forward_hook(patch))
    try:
        for start in range(0,len(cases),4):
            batch=cases[start:start+4]; tensors=batch_inputs(batch,model.device); current.update(start=start,attention=tensors[1])
            logits=forward(model,tensors)
            for j,c in enumerate(batch):
                options=logits[j,c['option_ids']]; foil=options.clone(); foil[c['target']]=-torch.inf
                margins.append(float((options[c['target']]-foil.logsumexp(0)).item())); correct.append(bool(options.argmax().item()==c['target']))
    finally:
        for h in handles: h.remove()
    return last,mean,np.array(margins),np.array(correct)

def terms_for(p,allowed,pair=True):
    terms=[]
    for i in allowed:
        terms.extend([('mask',i),('last',i),('mean',i)])
    if pair:
        for i,j in itertools.combinations(allowed,2): terms.extend([('pair_mask',i,j),('pair_last',i,j),('pair_mean',i,j)])
    return terms

def features(masks,signals,terms):
    # Flatten axes (case, mask) with masks varying fastest; every feature vanishes at mask=0.
    n=len(signals); m=len(masks); values=[]
    for term in terms:
        kind,i,*rest=term; value=np.broadcast_to(masks[None,:,i],(n,m)).copy()
        if rest: value*=masks[None,:,rest[0]]
        if kind=='last': value*=signals[:,i,0,None]
        elif kind=='mean': value*=signals[:,i,1,None]
        elif kind=='pair_last': value*=signals[:,i,0,None]*signals[:,rest[0],0,None]
        elif kind=='pair_mean': value*=signals[:,i,1,None]*signals[:,rest[0],1,None]
        values.append(value.reshape(-1))
    return np.array(values).T if values else np.zeros((n*m,0))

def sparse_fit(x,y,train,val,budget=8):
    if not x.shape[1]: return np.zeros(len(y)),dict(terms=[],weights=[],scales=[],alpha=None,validation_mse=float(np.mean(y[val]**2)))
    scale=np.sqrt((x[train]**2).mean(0)).clip(1e-8); a=x/scale
    # Forward selection uses training only. Validation chooses regularization, never test interventions.
    chosen=[]; residual=y[train].copy(); remaining=list(range(a.shape[1]))
    for _ in range(min(budget,a.shape[1])):
        scores=[abs(a[train,i]@residual)/max(np.linalg.norm(a[train,i]),1e-8) for i in remaining]
        i=remaining[int(np.argmax(scores))]
        if max(scores)<1e-9: break
        chosen.append(i); remaining.remove(i); b=a[train][:,chosen]
        residual=y[train]-b@np.linalg.solve(b.T@b+np.eye(len(chosen)),b.T@y[train])
    if not chosen: return np.zeros(len(y)),dict(terms=[],weights=[],scales=[],alpha=None,validation_mse=float(np.mean(y[val]**2)))
    best=None
    for alpha in (.01,.1,1.,10.,100.):
        b=a[train][:,chosen]; w=np.linalg.solve(b.T@b+alpha*np.eye(len(chosen)),b.T@y[train]); pred=a[:,chosen]@w
        error=float(np.mean((pred[val]-y[val])**2))
        if best is None or error<best[0]: best=(error,pred,w,alpha)
    return best[1],dict(terms=chosen,weights=best[2].tolist(),scales=scale[chosen].tolist(),alpha=best[3],validation_mse=best[0])

def interval(differences):
    a=np.asarray(differences); n=len(a)
    draws=np.random.default_rng(901).integers(0,n,(2000,n))
    return np.quantile(a[draws].mean(1),[.025,.975]).tolist()

def evaluate(motif,cases,masks,roles,last,means,margin):
    p=len(motif['parents']); t=len(motif['targets']); split=np.array([c['split'] for c in cases]); train=split=='train'; val=split=='validation'; test=split=='test'
    fitmask=np.array([r=='fit' for r in roles]); composition=np.array([r=='composition_test' for r in roles]); strength=np.array([r=='strength_test' for r in roles])
    trainrows=(train[:,None]&fitmask).reshape(-1); valrows=(val[:,None]&fitmask).reshape(-1)
    signals=np.stack([last[0,:,:p],means[0,:,:p]],-1)
    rms=np.sqrt((signals[train]**2).mean(0)).clip(1e-6); signals/=rms
    targetscale=np.sqrt((last[0,train,p:]**2).mean(0)).clip(1e-4)
    margin_scale=max(np.sqrt((margin[0,train]**2).mean()),1.)
    y=np.concatenate([(last[:,:,p:]-last[0:1,:,p:])/targetscale[None,None,:],((margin-margin[0:1])/margin_scale)[:,:,None]],2).transpose(1,0,2)
    adjacency=np.array(motif['adjacency']); predictions={}; rules={}; allfeature_cache={}
    for method in METHODS:
        preds=[]; equations=[]
        for output in range(t+1):
            allowed=list(range(p)) if output==t or method in ('independent_additive','dense_pair','best_single') else np.flatnonzero(adjacency[output]).tolist()
            if method.startswith('shuffled') and output<t:
                rng=np.random.default_rng(814+int(method[-1])+output*7); allowed=sorted(rng.choice(p,len(allowed),replace=False).tolist())
            pair=method in ('dependency_pair','dense_pair') or method.startswith('shuffled')
            if method=='best_single': choices=[[i] for i in range(p)]
            else: choices=[allowed]
            best=None
            for chosen in choices:
                terms=terms_for(p,chosen,pair); cachekey=tuple(terms)
                if cachekey not in allfeature_cache: allfeature_cache[cachekey]=features(masks,signals,terms)
                pred,fit=sparse_fit(allfeature_cache[cachekey],y[:,:,output].reshape(-1),trainrows,valrows)
                if best is None or fit['validation_mse']<best[0]: best=(fit['validation_mse'],pred,fit,terms,chosen)
            pred=best[1].reshape(len(cases),len(masks)); equation=best[2]
            equation['selected_terms']=[best[3][i] for i in equation.pop('terms')]; equation['allowed_parents']=best[4]
            preds.append(pred); equations.append(equation)
        predictions[method]=np.stack(preds,2); rules[method]=equations
    # A downstream bottleneck predicts output using fitted downstream deltas, not direct parent features.
    # Its training inputs are observed deltas; test inputs are the dependency model's predictions.
    btrain=y[:,:,:t].reshape(-1,t); btest=predictions['dependency_pair'][:,:,:t].reshape(-1,t)
    chosen=None
    for alpha in (.01,.1,1.,10.,100.):
        b=btrain[trainrows]; yy=y[:,:,-1].reshape(-1)[trainrows]
        w=np.linalg.solve(b.T@b+alpha*np.eye(t),b.T@yy)
        error=float(np.mean((btrain[valrows]@w-y[:,:,-1].reshape(-1)[valrows])**2))
        if chosen is None or error<chosen[0]: chosen=(error,w,alpha)
    predictions['downstream_bottleneck']=np.concatenate([predictions['dependency_pair'][:,:,:t],(btest@chosen[1]).reshape(len(cases),len(masks),1)],2)
    rules['downstream_bottleneck']=dict(weights=chosen[1].tolist(),alpha=chosen[2])
    metrics=[]
    for regime,maskids in [('unseen_joint',composition),('partial_strength',strength),('new_context_seen_masks',fitmask)]:
        for endpoint,outids in [('downstream',list(range(t))),('answer_margin',[t])]:
            actual=y[test][:,maskids][:,:,outids]; denominator=float(np.mean(actual**2))
            grapherr=np.mean((predictions['dependency_pair'][test][:,maskids][:,:,outids]-actual)**2,axis=(1,2))
            for method,pred in predictions.items():
                error=np.mean((pred[test][:,maskids][:,:,outids]-actual)**2,axis=(1,2)); delta=error-grapherr
                metrics.append(dict(method=method,regime=regime,endpoint=endpoint,n_prompts=int(test.sum()),n_masks=int(maskids.sum()),
                    rmse=float(np.sqrt(error.mean())),zero_predictor_rmse=float(np.sqrt(denominator)),relative_rmse=float(np.sqrt(error.mean()/denominator)) if denominator>1e-12 else None,
                    mse_advantage_of_dependency=float(delta.mean()),advantage_ci95=interval(delta),per_prompt_squared_error=error.tolist(),test_case_ids=[c['id'] for c in np.array(cases,dtype=object)[test]]))
    return dict(motif=motif,metrics=metrics,rules=rules,shuffled_changed_edges={method:int(sum(len(set(equation['allowed_parents']) ^ set(np.flatnonzero(adjacency[j]).tolist())) for j,equation in enumerate(rules[method][:t]))) for method in ['shuffled_0','shuffled_1','shuffled_2']},target_scales=targetscale.tolist(),parent_signal_rms=rms.tolist(),margin_scale=margin_scale),y,predictions

@torch.inference_mode()
def run(name,smoke=False):
    out=OUT/('smoke' if smoke else name); out.mkdir(parents=True,exist_ok=True)
    motifs=motifs_for(name)
    if smoke: motifs=[next(m for m in motifs if m['task']=='arcc')]
    meta=read(SOURCE/name/'metadata.json'); cache=ROOT.parent/'cache'
    tok=AutoTokenizer.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=cache,local_files_only=True)
    cases=new_cases(tok,name,smoke); save(out/'cases.json',cases); save(out/'motifs.json',motifs)
    save(out/'metadata.json',dict(model='Qwen/'+name,revision=meta['revision'],source=str(SOURCE/name),motifs=len(motifs),device='physical GPU1',scope='local adjacent-layer Up/Down motifs',rules_per_endpoint_cap=8))
    model=AutoModelForCausalLM.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=cache,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval(); model.requires_grad_(False)
    modules=module_map(model,('up_proj','down_proj')); nodes=sorted({tuple(n) for m in motifs for n in m['parents']+m['targets']})
    factors=get_factors(modules,nodes,model.device); results=[]
    for mi,m in enumerate(motifs):
        path=out/m['key']; path.mkdir(exist_ok=True)
        if (path/'result.json').exists() and npz_path(path/'raw.npz').exists() and (path/'mechanism.md').exists(): results.append(read(path/'result.json')); continue
        local=[c for c in cases if c['task']==m['task']]; parents=[tuple(n) for n in m['parents']]; targets=[tuple(n) for n in m['targets']]
        masks,roles,labels=design(len(parents)); lasts=[]; means=[]; margins=[]; correct=[]
        for maskid,mask in enumerate(masks):
            last,mean,margin,accuracy=observe(model,modules,factors,local,parents,targets,mask)
            lasts.append(last); means.append(mean); margins.append(margin); correct.append(accuracy)
            save(out/'status.json',dict(state='measuring',motif=mi+1,total=len(motifs),key=m['key'],mask=maskid+1,masks=len(masks)))
        lasts=np.array(lasts); means=np.array(means); margins=np.array(margins)
        result,y,preds=evaluate(m,local,masks,roles,lasts,means,margins)
        # Patch back the selected target contributions at the final token under the full parent intervention.
        ids=[i for i,c in enumerate(local) if c['split']=='test'][:8]; subset=[local[i] for i in ids]
        _,_,restored,_=observe(model,modules,factors,subset,parents,targets,np.ones(len(parents)),restore=lasts[0,ids,len(parents):])
        fullmask=next(i for i,mask in enumerate(masks) if np.all(mask==1))
        result['patch_back']=dict(case_ids=[c['id'] for c in subset],clean_margin=margins[0,ids].tolist(),parent_ablation_margin=margins[fullmask,ids].tolist(),restored_margin=restored.tolist(),
            scope='Restore selected downstream final-token output coefficients only; other pathways and positions remain altered.')
        result['clean_correct']=[bool(x) for x in correct[0]]
        write_rules(path,result)
        save(path/'result.json',result); save(path/'axes.json',dict(case_ids=[c['id'] for c in local],parents=parents,targets=targets,masks=masks.tolist(),mask_roles=roles,mask_labels=labels,coefficient_axis='parents followed by targets',target_endpoint='normalized downstream detector changes followed by normalized answer-margin change'))
        np.savez_compressed(npz_path(path/'raw.npz'),last=lasts,context_mean=means,margin=margins,correct=np.array(correct),normalized_outcomes=y,**{'prediction_'+k:v for k,v in preds.items()})
        results.append(result); save(out/'summary.json',results)
        print(name,m['key'],'complete',len(results),'/',len(motifs),flush=True)
        report()
    save(out/'status.json',dict(state='complete',motifs=len(motifs)))
    if smoke:
        result=results[0]
        assert all(np.isfinite(a['rmse']) for a in result['metrics'])
        assert all(len(eq['selected_terms'])<=8 for method,eqs in result['rules'].items() if method!='downstream_bottleneck' for eq in eqs)
        print('GPU mechanism smoke test passed',flush=True)
    report()

def write_rules(path,result):
    motif=result['motif']; lines=['# Local dependency mechanism', '', f"Motif: `{motif['key']}`", '',
        'These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.', '',
        '| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |', '|---|---|---:|---:|']
    for i,node in enumerate(motif['parents']):
        scale=result['parent_signal_rms'][i]
        lines.append(f'| {i} | {node} | {scale[0]:.6g} | {scale[1]:.6g} |')
    lines+=['', '`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.', '', '## Dependency rules', '']
    for j,equation in enumerate(result['rules']['dependency_pair']):
        target=motif['targets'][j] if j<len(motif['targets']) else 'answer margin (direct rule, without a mediation claim)'
        expression=[]
        for term,w,scale in zip(equation['selected_terms'],equation['weights'],equation['scales']):
            kind,i,*rest=term; label=f'm_{i}'
            if rest: label+=f' m_{rest[0]}'
            if kind=='last': label+=f' L_{i}'
            elif kind=='mean': label+=f' C_{i}'
            elif kind=='pair_last': label+=f' L_{i} L_{rest[0]}'
            elif kind=='pair_mean': label+=f' C_{i} C_{rest[0]}'
            expression.append(f'{w/scale:+.6g} ({label})')
        lines += [f'### Target {target}', '', '`predicted normalized change = '+(' '.join(expression) or '0')+'`', '',
            f"Selected terms: {len(expression)}; ridge alpha: {equation['alpha']}. Target normalization is stored in result.json.", '']
    lines+=['## Validation', '', 'Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.']
    (path/'mechanism.md').write_text('\n'.join(lines))

def report():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=['# Interventional validation of multi-DEU dependency mechanisms','','## Claim and scope','','This experiment tests whether small, readable dependency rules predict unseen combinations of interventions. It does not use token-list semantic consistency or an LLM judge. Predictive fidelity is evidence about a proposed mechanism, not by itself a certificate of human interpretability or safe pruning.','','## Equal-information follow-up','', 'The best_single predictor uses fewer input variables than multi-source predictors. Its win counts do not establish that the dependency grouping itself is special. [Training-free conditional sufficiency, necessity, exhaustive minimality and same-size controls](../20261208_211721_deu_group_sufficiency_v2/report.md) directly address that confound.','', '## Fixed design','','- Use the existing adaptive Up/Down task graphs for Qwen3-4B, Qwen3-8B and Qwen3-14B (the existing proxy for requested 13B), across eight reasoning datasets. Choose up to six motifs per task: Up/Down target anchors across early/middle/late depth bands, ranked only by original discovery calibration edge strengths. Each motif has up to four upstream DEUs and up to three next-layer target DEUs. This is local motif validation, not validation of every member or the whole cross-layer graph. Omitted incoming edges are recorded.','- New prompts use the same run_reasoning stripv3 loader; exclude graph-discovery and earlier graph-interpretability case IDs. Per task: 16 training, 8 validation and 16 test prompts. These evaluation prompts are not used to select graphs or rules.','- Ablate upstream DEU contributions at all token positions by strengths in [0,1], retaining normal attention and gate computation. Record signed final-token and masked context-mean coefficients, downstream detector changes, answer margins and accuracy.','- Train on all single-source and pair-source binary ablations; select ridge regularization on separate validation prompts with those intervention masks. Test unseen triple/full-group masks and two partial-strength patterns on new test prompts. Separately test seen masks on new prompts. No higher-order/partial-strength outcomes fit rules.','- Candidate rules are mask_i, mask_i times clean normalized source coefficient (last/context mean), and pair products of these features. At most eight terms per predicted endpoint; forward feature selection uses training only. No intercept: the clean intervention predicts zero change. Store every equation, coefficient, scaling factor and validation-selected alpha. Rules describe responses under tested ablations, not complete natural-language semantics.','- dependency_pair permits only discovered parents per downstream target and pair terms among those parents; dependency_additive drops pair terms. independent_additive permits all parents but only additive terms. dense_pair permits all parents and pair terms. best_single chooses one source per endpoint by validation error. Three shuffled models preserve target indegree but randomize parent identity; dense rows may be unchanged, limiting topology conclusions. Each method uses the same eight-term cap and regularization grid; actual term counts are retained.','- Direct answer-margin rules use all parents for every multi-parent method: their equality across graph and shuffled variants is expected. They cannot establish graph-mediated output effects. downstream_bottleneck instead predicts answer change from the dependency model\'s predicted target changes, with a separate linear readout fit on observed training deltas. This bottleneck and selected-target patch-back are distinct mediation diagnostics.','- Patch-back restores the selected downstream final-token output coefficients during full parent ablation, on up to eight test prompts. It cannot restore unmeasured positions or pathways; recovery is not guaranteed and is not automatically a complete mediation estimate.','- Normalize target coefficient changes by clean training RMS; normalize margin changes by max(clean training RMS,1). relative RMSE divides prediction RMSE by zero-change prediction RMSE (below 1 is better than zero). Near-zero outcomes are flagged with null ratios. Paired 95% bootstrap intervals resample test prompts, keeping all masks within a prompt together. These are exploratory pointwise intervals without multiple-testing adjustment.','- Model complexity is bounded but rules remain empirical approximations. Stronger effects alone are not the score; held-out prediction and same-budget controls are the evidence. Clean task accuracy and raw margins remain available so functional fidelity is not confused with task correctness.','- Raw NPZ arrays are stored centrally under npz_artifacts/preliminary/results/20261208_001139_deu_dependency_mechanisms_v1 and ignored by Git. JSON rules, per-prompt errors, figures and reports remain visible.','','## Results','']
    for name in MODELS:
        out=OUT/name; status=read(out/'status.json') if (out/'status.json').exists() else {'state':'queued'}
        lines += [f'### {name}','',f'Status: `{status}`','']
        if not (out/'summary.json').exists(): continue
        results=read(out/'summary.json')
        flat=[]
        for r in results:
            for metric in r['metrics']:
                flat.append(dict(motif=r['motif']['key'],task=r['motif']['task'],source_layer=r['motif']['source_layer'],target_layer=r['motif']['target_layer'],**{k:v for k,v in metric.items() if k not in ('per_prompt_squared_error','test_case_ids','advantage_ci95')},ci_low=metric['advantage_ci95'][0],ci_high=metric['advantage_ci95'][1]))
        with (out/'metrics.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
        labels=[r['motif']['key'] for r in results]; save(out/'figure_axes.json',dict(enumerate(labels)))
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        for ax,endpoint in zip(axes,['downstream','answer_margin']):
            for method in ['dependency_pair','independent_additive','dense_pair','best_single','downstream_bottleneck']:
                if endpoint=='downstream' and method=='downstream_bottleneck': continue
                values=[next(a['relative_rmse'] for a in r['metrics'] if a['method']==method and a['regime']=='unseen_joint' and a['endpoint']==endpoint) for r in results]
                ax.plot(range(len(results)),[np.nan if a is None else a for a in values],marker='.',label=method)
            ax.axhline(1,color='gray',ls=':',label='Zero-change baseline'); ax.set(xlabel='Motif index (figure_axes.json)',ylabel='RMSE / zero-change RMSE',title=endpoint.replace('_',' ')+' | unseen joint ablations'); ax.legend(fontsize=7)
        add_reading_guide(fig,['Each x position is one discovery-selected local motif; motif IDs and layers are listed in figure_axes.json.',
            'Y measures held-out prediction error relative to always predicting zero change; lower is better; the dotted line is the zero predictor.',
            'dependency_pair uses discovered parent identities plus pair rules; independent_additive ignores topology and interactions.',
            'dense_pair allows all parent pairs under the same eight-term cap; best_single selects one parent using validation prompts.',
            'downstream_bottleneck predicts answer change through predicted downstream responses, rather than direct source-to-answer rules.',
            'Left: normalized downstream detector changes. Right: normalized correct-answer margin changes. Test masks affect three or more parents.'])
        fig.savefig(out/'heldout_prediction.png',dpi=160); plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        comparators=['independent_additive','dependency_additive','dense_pair','best_single','shuffled_0','shuffled_1','shuffled_2']
        for col,regime in enumerate(['unseen_joint','partial_strength']):
            values=np.array([[next(a['mse_advantage_of_dependency'] for a in r['metrics'] if a['method']==method and a['regime']==regime and a['endpoint']=='downstream') for method in comparators] for r in results])
            limit=max(float(np.max(abs(values))),1e-5); im=axes[col].imshow(values,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
            axes[col].set_xticks(range(len(comparators)),['All sources\nadditive','Graph\nadditive','All sources\npairwise','Best single','Shuffle 0','Shuffle 1','Shuffle 2'],fontsize=8); axes[col].set_yticks(range(len(results))); axes[col].set(ylabel='Motif index',title=regime.replace('_',' '))
            fig.colorbar(im,ax=axes[col],label='Comparator MSE minus dependency-pair MSE',use_gridspec=False)
        add_reading_guide(fig,['Rows identify motifs in figure_axes.json; columns identify same-budget comparison models.',
            'Red means the dependency-pair rules have lower downstream prediction error; blue means the comparator has lower error.',
            'Left uses unseen triple/full-group ablations. Right uses withheld partial-strength interventions.',
            'dependency_additive retains graph edges without pair terms; independent_additive allows every source without pair terms.',
            'dense_pair allows every pair; best_single uses one validation-selected source; shuffled_0/1/2 preserve indegrees and shuffle sources.',
            'Colors are prediction-error differences, not significance. Prompt-paired confidence intervals and all equations are in summary.json.'])
        fig.savefig(out/'dependency_controls.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(13,4))
        ablated=[]; restored=[]
        for r in results:
            a=r['patch_back']; baseline=np.array(a['clean_margin'])
            ablated.append(float(np.mean(np.abs(np.array(a['parent_ablation_margin'])-baseline))))
            restored.append(float(np.mean(np.abs(np.array(a['restored_margin'])-baseline))))
        ax.plot(range(len(results)),ablated,'o-',label='Full parent ablation')
        ax.plot(range(len(results)),restored,'s-',label='Parent ablation + downstream patch-back')
        ax.set(xlabel='Motif index (figure_axes.json)',ylabel='Mean absolute answer-margin change from clean',title='Selected downstream contribution restoration')
        ax.legend(fontsize=8)
        add_reading_guide(fig,['X identifies each local motif; IDs are in figure_axes.json. Y measures absolute deviation from the clean answer margin.',
            'Full parent ablation removes every selected upstream DEU at all token positions.',
            'Downstream patch-back restores clean selected-target output coefficients at the final token while upstream DEUs stay ablated.',
            'Lower patched error indicates some recovery of clean behavior; higher error indicates no such recovery on these cases.',
            'At most eight held-out prompts are used per motif. This local restoration does not establish complete graph mediation.'])
        fig.savefig(out/'downstream_patch_back.png',dpi=160); plt.close(fig)
        lines += [f'Completed {len(results)} local motifs. [Rules and per-prompt errors]({name}/summary.json).','',f'![Held-out prediction]({name}/heldout_prediction.png)','',f'![Dependency controls]({name}/dependency_controls.png)', '', f'![Downstream patch back]({name}/downstream_patch_back.png)','', '| Comparator | Motifs where dependency rules have positive error-reduction CI |','|---|---:|']
        for method in comparators:
            count=sum(next(a['advantage_ci95'][0]>0 for a in r['metrics'] if a['method']==method and a['regime']=='unseen_joint' and a['endpoint']=='downstream') for r in results)
            lines.append(f'| {method} | {count}/{len(results)} |')
        lines += ['', '| Motif | Shuffled changed edges (three seeds) | Fitted mechanism |', '|---|---|---|']
        for r in results:
            key=r['motif']['key']
            lines.append(f'| {key} | {r.get("shuffled_changed_edges",{})} | [equations]({name}/{key}/mechanism.md) |')
        lines += ['','These local pointwise comparisons do not establish that an entire graph is interpretable. Read the stored rules and failure cases, and check whether shuffled controls actually changed parent identities.','']
    (OUT/'report.md').write_text('\n'.join(lines))

def self_test():
    rng=np.random.default_rng(78); p=4; masks,roles,_=design(p); n=80; signals=rng.normal(size=(n,p,2))
    terms=terms_for(p,list(range(p)),True); x=features(masks,signals,terms)
    pair_index=terms.index(('pair_mask',0,1)); y=2*x[:,pair_index]+.5*x[:,terms.index(('last',2))]
    train=np.repeat(np.arange(n)<40,len(masks))&np.tile(np.array(roles)=='fit',n)
    val=np.repeat((np.arange(n)>=40)&(np.arange(n)<60),len(masks))&np.tile(np.array(roles)=='fit',n)
    test=np.repeat(np.arange(n)>=60,len(masks))&np.tile(np.array(roles)=='composition_test',n)
    pred,fit=sparse_fit(x,y,train,val); additive=features(masks,signals,terms_for(p,list(range(p)),False)); baseline,_=sparse_fit(additive,y,train,val)
    assert np.mean((pred[test]-y[test])**2)<np.mean((baseline[test]-y[test])**2)
    assert np.max(abs(pred.reshape(n,-1)[:,0]))<1e-8
    assert len(fit['terms'])<=8
    print('Synthetic interaction / clean-zero / complexity checks passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--model',choices=MODELS); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--report',action='store_true'); parser.add_argument('--self-test',action='store_true'); args=parser.parse_args(); torch.set_num_threads(8)
    if args.self_test: self_test()
    elif args.report: report()
    else: run(args.model,args.smoke)
