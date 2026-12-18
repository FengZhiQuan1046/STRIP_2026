#!/usr/bin/env python3
"""Broad, auditable scans of cluster proportions versus distinct DEU score rankings."""
import argparse,csv,gc,hashlib,itertools,json,sys
from collections import defaultdict
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import torch
from scipy.stats import rankdata
from transformers import AutoModelForCausalLM
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from deu_circuits import MODELS,TASKS,module_map,batch_inputs,forward,margins,save
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=ROOT/'preliminary/results/20261208_225657_token_cluster_basis_v1'
SOURCE=ROOT/'preliminary/results/20261207_033628_reasoning_deu_circuits_up_down'
OUT=ROOT/'preliminary/results/20261209_040236_cluster_rank_patterns_v1'
REPS=['raw','stable','projection','seed37','orthogonal']
FIELDS=dict(raw='raw_coefficients',stable='stable_coefficients',projection='centroid_projections',seed37='seed37_coefficients',orthogonal='orthogonal_control')
CATALOG={}
VERSION='rank_scan_175_v2'

def read(p): return json.loads(p.read_text())
def stable_seed(text): return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)
def bh(p):
    p=np.asarray(p,float); order=np.argsort(p); q=np.empty(len(p)); q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1); return q

def case_for(name):
    fixed=read(BASE/'input_tfidf'/name/'selection.json')
    rows=read(ROOT/'preliminary/results/20261208_001139_deu_dependency_mechanisms_v1'/name/'cases.json')
    return next(c for c in rows if c['id']==fixed['case_id'] and c['task']==fixed['task'])

def capture_fixed_input(name):
    out=OUT/name; out.mkdir(parents=True,exist_ok=True)
    if (out/'capture_complete.json').exists(): return
    meta=read(BASE/name/'metadata.json'); case=case_for(name)
    model=AutoModelForCausalLM.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False); modules=module_map(model,('up_proj','down_proj')); collected={}; handles=[]
    embedding=model.get_input_embeddings()
    handles.append(embedding.register_forward_hook(lambda _m,_i,o:o.detach().requires_grad_()))
    for (layer,site),module in modules.items():
        def hook(mod,inputs,output,key=(layer,site),site=site):
            left=inputs[0][0] if site=='up_proj' else output[0]
            if site=='down_proj' and mod.bias is not None: left=left-mod.bias
            collected[key]=dict(left=left.detach().float().cpu().numpy())
            def gradient(g):
                with torch.no_grad():
                    right=g[0].float()@mod.weight.detach().float() if site=='up_proj' else g[0].float()
                    collected[key]['right']=right.cpu().numpy()
            output.register_hook(gradient)
        handles.append(module.register_forward_hook(hook))
    try:
        logits=forward(model,batch_inputs([case],model.device)); objective,correct=margins(logits,batch_inputs([case],model.device)); objective.sum().backward()
        target=case['option_ids'][case['target']]
        head=model.get_output_embeddings().weight[target].detach().float().cpu().numpy()
        for (layer,site),arrays in collected.items():
            np.savez_compressed(npz_path(out/'capture'/f'{layer:02d}_{site}.npz'),**arrays)
        np.savez_compressed(npz_path(out/'capture'/'target_head.npz'),target_head=head)
        save(out/'capture_complete.json',dict(model=name,revision=meta['revision'],case=case,correct=bool(correct.item()),answer_margin=float(objective.item()),
            objective='Correct-option logit minus logsumexp of other option logits',
            up_formula='left=h_up; right=W_up^T gradient_up_output; score_i=sum_positions (v_i dot left)*(v_i dot right)',
            down_formula='left=W_down h; right=gradient_down_output; score_i=sum_positions (u_i dot left)*(u_i dot right)',
            attribution_scope='Exact first-order linear-component contraction, not ablation effect or original NaNA SCA. Down direct-head SCA is retained separately.'))
    finally:
        for h in handles: h.remove()
    del model,logits,collected; gc.collect(); torch.cuda.empty_cache()
    print(name,'fixed-input gradient capture complete',flush=True)

def cached_cases(name): return [c for c in read(SOURCE/name/'cases.json') if c['split']=='fit']

def cached_orders(name,layer,site,native_s):
    cases=cached_cases(name)
    with np.load(npz_path(SOURCE/name/'screen'/f'{layer:02d}_{site}.npz')) as a:
        proxy=a['margin_proxy']; detector=a['coefficients']; sv=a['singular_values']
    assert len(cases)==len(proxy) and proxy.shape[1]==len(native_s)
    mismatch=float(np.linalg.norm(sv-native_s)/max(np.linalg.norm(native_s),1e-12))
    if mismatch>2e-4: raise RuntimeError('Cached versus native singular spectrum mismatch')
    orders={}; definitions={}
    def add(key,value,definition): orders[key]=np.asarray(value,float); definitions[key]=definition
    add('singular_value',native_s,'Singular value (static spectral strength), descending; not input contribution')
    add('pooled_abs_mean_proxy',abs(proxy.mean(0)),'abs(mean gradient-margin proxy over 96 cached calibration prompts)')
    add('pooled_mean_abs_proxy',abs(proxy).mean(0),'mean(abs(gradient-margin proxy)) over 96 cached calibration prompts')
    add('pooled_signed_mean_proxy',proxy.mean(0),'signed mean gradient-margin proxy; positive contributors before inhibitors')
    add('pooled_detector_rms_last',np.sqrt((detector[:,1]**2).mean(0)),'RMS native detector coefficient at the final prompt token, 96 cached prompts')
    add('pooled_detector_rms_context',np.sqrt((detector[:,0]**2).mean(0)),'RMS context-mean native detector coefficient, 96 cached prompts')
    representatives={}
    for task in TASKS:
        ids=[i for i,c in enumerate(cases) if c['task']==task]; local=proxy[ids]
        add(task+'_abs_mean_proxy',abs(local.mean(0)),f'abs(mean gradient-margin proxy) over {len(ids)} cached {task} calibration prompts')
        add(task+'_signed_mean_proxy',local.mean(0),f'signed mean gradient-margin proxy over {len(ids)} cached {task} prompts')
        add(task+'_representative_abs_proxy',abs(local[0]),f'abs(gradient-margin proxy) for first cached {task} calibration prompt; not the TF-IDF query')
        representatives[task]=cases[ids[0]]
    return orders,definitions,dict(cached_spectrum_relative_difference=mismatch,representative_cases=representatives,
        caveat='Cached proxy directions match by singular rank; near-degenerate eigenvectors may rotate relative to the native gesvd basis. Fixed-input native scores avoid this alignment issue.')

@torch.inference_mode()
def native_input_orders(name,layer,site,q,s,device):
    with np.load(npz_path(OUT/name/'capture'/f'{layer:02d}_{site}.npz')) as a:
        left=torch.tensor(a['left'],device=device); right=torch.tensor(a['right'],device=device)
    a=left@q; b=right@q; products=a*b
    score_last=products[-1]; score_all=products.sum(0)
    actual=(left*right).sum(); error=float(abs(score_all.sum()-actual)/max(float(left.norm()*right.norm()),1e-12))
    if error>2e-3: raise RuntimeError(f'Native rank attribution contraction error {error}')
    if site=='up_proj':
        detector=a[-1]*s; valid=s>s[0]*1e-6; effector=torch.where(valid,b[-1]/s.clamp_min(1e-12),torch.zeros_like(s))
    else: detector=a[-1]; effector=b[-1]
    result={
      'fixed_input_gradient_abs_last':score_last.abs(),
      'fixed_input_gradient_abs_all_positions':score_all.abs(),
      'fixed_input_gradient_signed_all_positions':score_all,
      'fixed_input_detector_abs_last':detector.abs(),
      'fixed_input_effector_abs_last':effector.abs()}
    definitions={
      'fixed_input_gradient_abs_last':'abs(native first-order correct-margin contribution) at final token of the fixed TF-IDF query',
      'fixed_input_gradient_abs_all_positions':'abs(sum over positions of native first-order correct-margin contribution), fixed TF-IDF query',
      'fixed_input_gradient_signed_all_positions':'signed sum-position native correct-margin contribution, positive first',
      'fixed_input_detector_abs_last':'abs(native detector coefficient), final token of the fixed TF-IDF query',
      'fixed_input_effector_abs_last':'abs(native gradient-effector factor), fixed TF-IDF query; tiny-Up-singular-value factors excluded'}
    if site=='down_proj':
        with np.load(npz_path(OUT/name/'capture'/'target_head.npz')) as z: head=torch.tensor(z['target_head'],device=device)
        sca=a[-1]*(q.T@head)
        result['fixed_input_down_direct_sca_abs']=sca.abs(); result['fixed_input_down_direct_sca_signed']=sca
        definitions['fixed_input_down_direct_sca_abs']='abs(detector times target LM-head alignment), final token; local NaNA-style direct readout, not final causal effect'
        definitions['fixed_input_down_direct_sca_signed']='signed detector times target LM-head alignment, final token; positive local direct-logit contribution first'
    return {key:value.cpu().numpy().astype(float) for key,value in result.items()},definitions,error


def model_context(name):
    root=BASE/name; clusters=read(root/'clusters_seed17.json')
    with np.load(npz_path(root/'basis_seed17.npz')) as z: labels=z['labels'].copy(); centers=z['centers'].copy()
    with np.load(npz_path(BASE/'input_tfidf'/name/'tfidf_counts.npz')) as z: idf={key:z[key].copy() for key in z.files if key!='background_counts'}
    selection=read(BASE/'input_tfidf'/name/'selection.json')
    pos=[]
    for cluster in clusters:
        counts=defaultdict(float)
        for member in cluster['members']:
            tags=member['parts_of_speech']
            for tag in tags: counts[tag]+=1/max(len(tags),1)
        pos.append(max(counts.values())/cluster['size'] if counts else 0)
    return dict(clusters=clusters,labels=labels,centers=centers,idf=idf,selection=selection,cluster_sizes=np.array([c['size'] for c in clusters]),pos_purity=np.array(pos))


def precompute_anchors(name,context,limit_layers=None):
    """Choose anchor clusters from even layers only; odd layers independently test their reuse."""
    anchors={}; root=BASE/name
    paths=sorted(root.glob('layer_*_proj'))
    if limit_layers: paths=[p for p in paths if int(p.name.split('_')[1])<limit_layers]
    counts={}
    for path in paths:
        layer=int(path.name.split('_')[1]); site='_'.join(path.name.split('_')[2:])
        if layer%2: continue
        with np.load(npz_path(path/'coordinates.npz')) as z:
            ids=z['top_token_indices']; s=z['singular_values']; q=torch.tensor(z['directions'],device='cuda')
        orders,defs,_=cached_orders(name,layer,site,s)
        extra,_,_=native_input_orders(name,layer,site,q,torch.tensor(s,device='cuda'),torch.device('cuda')); orders.update(extra)
        del q
        save(OUT/'status.json',dict(state='building_even_layer_anchors',model=name,layer=layer,module=site))
        print(name,layer,site,'anchor evidence collected',flush=True)
        for order,score in orders.items():
            key=site+'/'+order
            if key not in counts: counts[key]=np.zeros(len(context['clusters']),np.int64)
            leading=np.argsort(-score,kind='stable')[:max(2,len(s)//10)]
            counts[key]+=np.bincount(context['labels'][ids[:,leading].reshape(-1)],minlength=len(context['clusters']))
    for key,value in counts.items(): anchors[key]=np.argsort(-value,kind='stable')[:12].tolist()
    save(OUT/name/'even_layer_anchors.json',dict(policy='Top token-cluster frequencies among top-score 10% directions, even layers only; confirmation uses odd layers.',anchors=anchors))
    return anchors


def put(metrics,key,values,label,kind='share',family='concentration',confirmation=True):
    metrics[key]=np.asarray(values,float)
    CATALOG[key]=dict(label=label,kind=kind,family=family,larger_means='More of this property; not necessarily more interpretable',confirmation_eligible=confirmation)

@torch.inference_mode()
def module_metrics(name,layer,site,context,device):
    path=BASE/name/f'layer_{layer:02d}_{site}'; metrics={}; profiles={}; artifacts={}
    with np.load(npz_path(path/'coordinates.npz')) as z:
        q=torch.tensor(z['directions'],device=device); s=z['singular_values'].copy(); topids=z['top_token_indices'].copy(); topscore=z['top_token_scores'].copy()
        for rep in REPS:
            c=torch.tensor(z[FIELDS[rep]],device=device,dtype=torch.float64); a=c.abs(); ordered=a.sort(dim=0,descending=True).values
            total=a.sum(0).clamp_min(1e-30); total2=(a*a).sum(0).clamp_min(1e-30); p=a/total
            entropy=-(p*p.clamp_min(1e-30).log()).sum(0); k=len(a)
            for n in (1,2,4,8,16,32,64,128): put(metrics,f'{rep}_top{n}_l1',(ordered[:n].sum(0)/total).cpu().numpy(),f'{rep}: top-{n} absolute coordinate share')
            for n in (1,4,16,64): put(metrics,f'{rep}_top{n}_l2',((ordered[:n]**2).sum(0)/total2).cpu().numpy(),f'{rep}: top-{n} coefficient-square share (not physical energy)')
            for threshold in (.005,.01,.05,.5):
                put(metrics,rep+'_top1_l1_ge_'+str(threshold),(ordered[0]/total>=threshold).double().cpu().numpy(),rep+f': fraction with top-cluster L1 share >= {threshold}','binary','concentration')
            for threshold in (.1,.5):
                put(metrics,rep+'_top1_l2_ge_'+str(threshold),(ordered[0]**2/total2>=threshold).double().cpu().numpy(),rep+f': fraction with top-cluster coefficient-square share >= {threshold}','binary','concentration')
            put(metrics,rep+'_entropy_concentration',(1-entropy/np.log(k)).cpu().numpy(),rep+': one minus normalized absolute-coordinate entropy')
            put(metrics,rep+'_hhi',(p*p).sum(0).cpu().numpy(),rep+': sum of squared absolute-coordinate shares')
            put(metrics,rep+'_effective_sparsity',(1-entropy.exp()/k).cpu().numpy(),rep+': one minus effective-cluster fraction')
            weights=torch.arange(k,0,-1,device=device,dtype=torch.float64)[:,None]
            gini=(2*(weights*ordered).sum(0)/(k*total)-(k+1)/k)
            put(metrics,rep+'_gini',gini.cpu().numpy(),rep+': Gini coefficient of absolute cluster coordinates')
            put(metrics,rep+'_top1_to_top2',(ordered[0]/ordered[1].clamp_min(1e-30)).cpu().numpy(),rep+': largest/second-largest absolute coefficient','ratio')
            put(metrics,rep+'_coefficient_norm',(a*a).sum(0).sqrt().cpu().numpy(),rep+': expansion-vector norm','amplitude','diagnostic')
            if rep in ('raw','stable','projection'):
                profiles[rep]=p.float(); artifacts[rep+'_argmax']=a.argmax(0).cpu().numpy(); artifacts[rep+'_top8']=a.topk(8,dim=0).indices.cpu().numpy()
                idf=context['idf']; present=idf['input_counts']>0; rare=idf['document_frequency']<=1; common=idf['document_frequency']>=32
                masks={'input_present':present,'rare_document':rare,'common_document':common,'rare_other_task':idf['other_task_frequency']<=1,'common_other_task':idf['other_task_frequency']>=5}
                for label,mask in masks.items(): put(metrics,rep+'_'+label+'_mass',p[torch.tensor(mask,device=device)].sum(0).cpu().numpy(),rep+': coordinate share in '+label+' clusters',family='input_frequency')
                ranking=np.argsort(-idf['score'],kind='stable'); ranking=ranking[idf['score'][ranking]>0]
                for n in (1,3,5): put(metrics,f'{rep}_input_tfidf_top{n}_mass',p[torch.tensor(ranking[:n],device=device)].sum(0).cpu().numpy(),rep+f': mass in top {n} fixed-input TF-IDF clusters',family='input_frequency')
                weight=torch.tensor(idf['score']/max(float(idf['score'].max()),1e-30),device=device)
                put(metrics,rep+'_input_tfidf_weighted_mass',(weight[:,None]*p).sum(0).cpu().numpy(),rep+': TF-IDF-weighted coordinate share, weights scaled to [0,1]',family='input_frequency')
                sizes=torch.tensor(context['cluster_sizes']/context['cluster_sizes'].max(),device=device)
                put(metrics,rep+'_large_cluster_mass',(sizes[:,None]*p).sum(0).cpu().numpy(),rep+': size-weighted coordinate share','share','structural')
                pos=torch.tensor(context['pos_purity'],device=device)
                put(metrics,rep+'_pos_purity_mass',(pos[:,None]*p).sum(0).cpu().numpy(),rep+': grammatical-category-purity weighted coordinate share','share','structural')
            if rep=='stable':
                reconstruction=torch.tensor(context['centers'].T,device=device,dtype=torch.float64)@c
                error=(reconstruction-q.double()).norm(dim=0)
                put(metrics,'stable_reconstruction_fidelity',(1-error).clamp(0,1).cpu().numpy(),'One minus stable-inverse reconstruction error','share','diagnostic')
            del c,a,p,ordered
        labels=context['labels'][topids]; k=len(context['clusters']); n=len(s); tokenstats={}
        for si,sign in [(0,'positive'),(1,'negative')]:
            purity=[]; entropy=[]; top2=[]; top4=[]
            for row in labels[si]:
                counts=np.bincount(row,minlength=k); counts=np.sort(counts[counts>0])[::-1]; prob=counts/20
                purity.append(prob[0]); top2.append(prob[:2].sum()); top4.append(prob[:4].sum()); entropy.append(1+np.sum(prob*np.log(prob))/np.log(20))
            tokenstats[sign]=np.array(purity)
            for label,values in [('purity',purity),('top2_cluster_share',top2),('top4_cluster_share',top4),('entropy_concentration',entropy)]: put(metrics,f'tokens_{sign}_{label}',values,f'{sign} top-20 tokens: {label}','share','vocabulary')
            put(metrics,'tokens_'+sign+'_peak_alignment',topscore[si,:,0],sign+' peak normalized lexical alignment','alignment','vocabulary')
        put(metrics,'tokens_either_sign_purity',np.maximum(tokenstats['positive'],tokenstats['negative']),'Maximum single-cluster purity over both signed token lists','share','vocabulary')
        overlap=[]
        for a,b in zip(labels[0],labels[1]): overlap.append(sum((__import__('collections').Counter(a)&__import__('collections').Counter(b)).values())/20)
        put(metrics,'tokens_opposite_sign_overlap',overlap,'Shared-cluster mass between positive and negative top-20 tokens','share','structural')
        put(metrics,'tokens_mean_alignment',topscore.mean((0,2)),'Mean alignment magnitude across both top-20 lists','alignment','vocabulary')
        rawarg=artifacts['raw_argmax']; stablearg=artifacts['stable_argmax']
        put(metrics,'raw_stable_top1_agreement',(rawarg==stablearg).astype(float),'Raw/stable largest-cluster agreement','binary','diagnostic')
        agreement=np.array([len(set(a)&set(b))/8 for a,b in zip(artifacts['raw_top8'].T,artifacts['stable_top8'].T)])
        put(metrics,'raw_stable_top8_overlap',agreement,'Raw/stable top-eight cluster overlap','share','diagnostic')
        put(metrics,'raw_stable_profile_agreement',(1-.5*(profiles['raw']-profiles['stable']).abs().sum(0)).cpu().numpy(),'One minus total-variation distance of raw/stable absolute-coordinate shares','share','diagnostic')
        put(metrics,'raw_top_cluster_is_singleton',(context['cluster_sizes'][rawarg]==1).astype(float),'Largest raw coordinate belongs to a one-token cluster','binary','structural')
        put(metrics,'raw_top_cluster_size',context['cluster_sizes'][rawarg]/context['cluster_sizes'].max(),'Size of largest-coordinate cluster / largest cluster size','share','structural')
    return metrics,profiles,q,s


def statistic_scan(scores,metrics,device,permutations):
    keys=list(metrics); y=np.column_stack([metrics[key] for key in keys]); n=len(scores)
    x=rankdata(scores).astype(float); x-=x.mean(); xnorm=np.linalg.norm(x)
    ranked=rankdata(y,axis=0); ranked-=ranked.mean(0); ynorm=np.linalg.norm(ranked,axis=0)
    variable=(ynorm>1e-12)&(xnorm>1e-12)
    ranked/=np.maximum(ynorm,1e-30); x/=max(xnorm,1e-30)
    order=np.argsort(-scores,kind='stable'); ranked=ranked[order]; x=x[order]; ordered=y[order]
    rho=x@ranked; rho[~variable]=0
    rng=np.random.default_rng(251); blocks=np.array_split(np.arange(n),20)
    weights=np.empty((permutations,n),np.float32)
    for b in range(permutations):
        perm=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]); weights[b,perm]=x
    null=(torch.tensor(weights,device=device)@torch.tensor(ranked,device=device,dtype=torch.float32)).cpu().numpy()
    p=(1+(null>=rho[None,:]-1e-8).sum(0))/(permutations+1); p[~variable]=1
    q=bh(p); bins=np.array_split(np.arange(n),20); means=np.array([ordered[ids].mean(0) for ids in bins]); overall=y.mean(0)
    enrichment=means/np.where(abs(overall)>1e-15,overall,np.nan)
    rows=[]; count=max(1,n//10)
    for j,key in enumerate(keys):
        top=float(ordered[:count,j].mean()); bottom=float(ordered[-count:,j].mean()); relative=top/bottom if abs(bottom)>1e-15 else None
        heads={str(fraction):float(ordered[:max(1,int(n*fraction)),j].mean()) for fraction in (.01,.05,.1,.25)}
        middle=float(ordered[n//4:3*n//4,j].mean()); total=float(y[:,j].sum())
        extra={f'top{int(fraction*100)}_enrichment':heads[str(fraction)]/overall[j] if abs(overall[j])>1e-15 else None for fraction in (.01,.05,.1,.25)}
        extra.update({f'top{int(fraction*100)}_total_metric_share':float(ordered[:max(1,int(n*fraction)),j].sum()/total) if abs(total)>1e-15 else None for fraction in (.01,.05,.1,.25)})
        rows.append(dict(metric=key,rho=float(rho[j]),p_block_shuffle=float(p[j]),q_within_group_metrics=float(q[j]),variable=bool(variable[j]),top10_mean=top,bottom10_mean=bottom,top_bottom_ratio=relative,
            overall_mean=float(overall[j]),positive_adjacent_bin_fraction=float((np.diff(means[:,j])<=0).mean()),middle25_75_mean=middle,peak_bin_percentile=float((means[:,j].argmax()+.5)*5),**extra,confirmation_layer=False,kind=CATALOG.get(key,{}).get('kind','unknown'),family=CATALOG.get(key,{}).get('family','unknown')))
    return rows,dict(keys=keys,mean=means,enrichment=enrichment,bin_rank_percent=(np.arange(20)+.5)*5,order=order)


def plot_group(path,name,layer,site,ordername,definition,curve,score):
    groups=[
      ('Stable cluster concentration',['stable_top1_l1','stable_entropy_concentration','stable_gini','stable_effective_sparsity']),
      ('Top-cluster share across coordinate systems',[r+'_top1_l1' for r in REPS]),
      ('Cumulative stable-coordinate share',[f'stable_top{k}_l1' for k in (1,4,16,64)]),
      ('Token-list cluster purity / lexical alignment',['tokens_positive_purity','tokens_negative_purity','tokens_either_sign_purity','tokens_mean_alignment']),
      ('Input-specific and frequency-defined clusters',['stable_input_tfidf_top1_mass','stable_input_tfidf_top3_mass','stable_input_tfidf_weighted_mass','stable_rare_document_mass','stable_crossfit_anchor12_mass'])]
    short_labels={**{r+'_top1_l1':label for r,label in [('raw','Raw inverse: top-1 share'),('stable','Truncated inverse: top-1 share'),('projection','Centroid projection: top-1 share'),('seed37','Second clustering: top-1 share'),('orthogonal','Orthogonal control: top-1 share')]},'stable_entropy_concentration':'1 - normalized entropy','stable_gini':'Gini concentration','stable_effective_sparsity':'1 - effective-cluster fraction','tokens_positive_purity':'Positive token-list purity','tokens_negative_purity':'Negative token-list purity','tokens_either_sign_purity':'Best-sign token-list purity','tokens_mean_alignment':'Mean top-token alignment','stable_input_tfidf_top1_mass':'Input TF-IDF: top cluster share','stable_input_tfidf_top3_mass':'Input TF-IDF: top-three cluster share','stable_input_tfidf_weighted_mass':'Input TF-IDF weighted share','stable_rare_document_mass':'Rare-document cluster share','stable_crossfit_anchor12_mass':'Even-layer anchor cluster share'}
    short_labels.update({f'stable_top{k}_l1':f'Top-{k} absolute share' for k in (1,4,16,64)})
    fig,axes=plt.subplots(3,2,figsize=(18,13)); axes=axes.ravel(); xpos=curve['bin_rank_percent']; lookup={key:i for i,key in enumerate(curve['keys'])}
    for ax,(title,keys) in zip(axes,groups):
        for key in keys:
            if key not in lookup: continue
            value=curve['enrichment'][:,lookup[key]]
            if np.isfinite(value).all(): ax.plot(xpos,value,marker='.',label=short_labels.get(key,key))
        ax.axhline(1,color='gray',ls=':'); ax.set(title=title,xlabel='Score-rank percentile (0 = highest score)',ylabel='Bin mean / all-direction mean'); ax.legend(fontsize=6.5)
    score=np.asarray(score)[curve['order']]; shifted=score-score.min(); shifted/=max(float(shifted.max()),1e-30)
    bins=np.array_split(shifted,20); axes[5].plot(xpos,[a.mean() for a in bins],marker='o',color='black')
    axes[5].set(title='Sorting-score control (tautological; excluded from findings)',xlabel='Score-rank percentile (0 = highest score)',ylabel='Sorting score scaled to [0,1]')
    for ax in axes: ax.set_xlim(0,100)
    fig.suptitle(f'{name} | layer {layer} | {site}\nOrder: {ordername}',fontsize=13)
    add_reading_guide(fig,[
       'Sorting definition: '+definition[:165],
       'In the first five panels, X ranks directions by this score. Y=1 is the overall mean; Y=1.2 means 20% above that metric\'s overall mean.',
       'Each point averages a 5% rank bin. A left-to-right decline is the sought high-score/high-proportion pattern; exact raw shares are in curve_bins.csv.',
       'raw/stable/projection/seed37/orthogonal denote centroid inverse, truncated inverse, centroid cosine, second clustering, and orthogonal-basis control.',
       'top-k L1 is the absolute coordinate share in the k largest clusters; entropy/Gini measure concentration, not semantic interpretability.',
       'Input TF-IDF refers to the fixed brain-protection ARC query; cached representative-input orders use different explicitly recorded prompts.',
       'crossfit anchors are chosen using even layers only; odd layers test their reuse. All metrics and hypotheses are listed in metric_catalog.json.',
       'The black sorting-score control decreases by construction. A candidate trend must survive block-order nulls, numerical controls and layer/model replication.'
    ])
    fig.savefig(path/'rank_curves.png',dpi=145); plt.close(fig)


def write_metric_viewer(path,name,layer,site,ordername,definition,curve,stats):
    import html
    payload=dict(keys=curve['keys'],x=curve['bin_rank_percent'].tolist(),raw=curve['mean'].T.tolist(),
        relative=[[float(v) if np.isfinite(v) else None for v in row] for row in curve['enrichment'].T],
        labels=[CATALOG[key]['label'] for key in curve['keys']],stats=stats)
    data=json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    title=html.escape(f'{name} | layer {layer} | {site} | {ordername}')
    text=r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Cluster rank metric viewer</title>
<style>body{font:16px system-ui;margin:28px;max-width:1200px;color:#18202b}select{max-width:100%;padding:8px;margin:8px 14px 8px 0}canvas{width:100%;height:auto;border:1px solid #ddd}li{margin:9px 0}#statistics{white-space:pre-wrap;background:#f3f5f7;padding:14px}</style>
<h2>__TITLE__</h2><p>Sorting definition: __DEFINITION__</p>
<label>Metric <select id="metric"></select></label><label>Display <select id="display"><option value="raw">Raw bin mean</option><option value="relative">Bin mean / all-direction mean</option></select></label>
<p id="label"></p><canvas id="canvas" width="1150" height="480"></canvas><pre id="statistics"></pre>
<ul><li>X is score-rank percentile: 0 is the highest-scoring direction. Each point averages one of 20 bins.</li>
<li>Raw mode shows actual metric units; relative mode shows enrichment (1 = the all-direction mean). These are different quantities.</li>
<li>The selected metric is not weighted by the sorting score. All metrics and negative/null results are available.</li>
<li>Spearman rho &gt; 0 means larger metric values tend to occur at higher scores. Block-shuffle P and BH Q are exploratory within-group diagnostics.</li>
<li>Even layers are discovery; odd layers are confirmation. More concentration or lexical alignment is not automatically more interpretable or more prunable.</li>
<li>Coefficient-square shares in an oblique basis are not physical explained energy. See the report for numerical, vocabulary and context controls.</li></ul>
<script>const D=__DATA__; const metric=document.getElementById('metric'), display=document.getElementById('display');
D.keys.forEach((key,i)=>{const o=document.createElement('option');o.value=i;o.textContent=key+' — '+D.labels[i];metric.appendChild(o)});
function fmt(x){return x===null?'undefined':Number(x).toPrecision(5)};
function draw(){const i=Number(metric.value),relative=display.value==='relative',y=(relative?D.relative:D.raw)[i];
 document.getElementById('label').textContent=D.labels[i]; const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d');ctx.clearRect(0,0,1150,480);
 const valid=y.filter(v=>v!==null&&Number.isFinite(v)); if(!valid.length){ctx.fillText('Undefined: the metric has zero overall mean.',100,100);return;}
 let low=relative?Math.min(...valid,1):Math.min(0,...valid),high=Math.max(...valid,relative?1:0);if(high===low)high=low+1; const pad=(high-low)*.08;high+=pad;if(relative)low-=pad;
 const X=x=>100+1010*x/100,Y=v=>400-350*(v-low)/(high-low);ctx.font='14px system-ui';ctx.strokeStyle='#bbb';ctx.fillStyle='#333';
 for(let j=0;j<=5;j++){let v=low+(high-low)*j/5;ctx.beginPath();ctx.moveTo(100,Y(v));ctx.lineTo(1110,Y(v));ctx.stroke();ctx.fillText(fmt(v),12,Y(v)+4)}
 for(let j=0;j<=5;j++){const x=j*20;ctx.fillText(x,X(x)-7,425)}
 if(relative){ctx.setLineDash([5,5]);ctx.strokeStyle='#777';ctx.beginPath();ctx.moveTo(100,Y(1));ctx.lineTo(1110,Y(1));ctx.stroke();ctx.setLineDash([])}
 ctx.strokeStyle='#1769aa';ctx.lineWidth=2;ctx.beginPath();let active=false;y.forEach((v,j)=>{if(v===null||!Number.isFinite(v)){active=false;return;}if(!active){ctx.moveTo(X(D.x[j]),Y(v));active=true;}else ctx.lineTo(X(D.x[j]),Y(v));});ctx.stroke();
 ctx.fillStyle='#1769aa';y.forEach((v,j)=>{if(v===null||!Number.isFinite(v))return;ctx.beginPath();ctx.arc(X(D.x[j]),Y(v),3,0,2*Math.PI);ctx.fill()});
 ctx.fillStyle='#333';ctx.fillText('Score-rank percentile (0 = highest score)',420,462);ctx.fillText(relative?'Y: bin mean / all-direction mean':'Y: raw bin mean (metric units)',100,24);
 const s=D.stats[i];document.getElementById('statistics').textContent='Metric: '+s.metric+'\nKind/family: '+s.kind+' / '+s.family+'\nSpearman rho: '+fmt(s.rho)+'  | block-shuffle P: '+fmt(s.p_block_shuffle)+'  | within-group BH Q: '+fmt(s.q_within_group_metrics)+'\nTop-10% mean: '+fmt(s.top10_mean)+'  | bottom-10% mean: '+fmt(s.bottom10_mean)+'  | ratio: '+fmt(s.top_bottom_ratio)+'\nTop-1/5/10/25% enrichment: '+[s.top1_enrichment,s.top5_enrichment,s.top10_enrichment,s.top25_enrichment].map(fmt).join(' / ');}
metric.addEventListener('change',draw);display.addEventListener('change',draw);draw();</script></html>"""
    text=text.replace('__TITLE__',title).replace('__DEFINITION__',html.escape(definition)).replace('__DATA__',data)
    (path/'all_metrics.html').write_text(text)


def scan_module(name,layer,site,context,anchors,device,permutations,order_limit=None):
    out=OUT/name/f'layer_{layer:02d}_{site}'; out.mkdir(parents=True,exist_ok=True)
    metrics,profiles,q,s=module_metrics(name,layer,site,context,device)
    orders,definitions,audit=cached_orders(name,layer,site,s)
    native,ndef,attribution_error=native_input_orders(name,layer,site,q,torch.tensor(s,device=device),device); orders.update(native); definitions.update(ndef)
    save(out/'ranking_definitions.json',dict(definitions=definitions,audit=audit,native_contraction_error=attribution_error,near_degenerate_gap_fraction=float((((s[:-1]-s[1:])/np.maximum(s[:-1],1e-20))<1e-4).mean())))
    basekeys=list(metrics)
    np.savez_compressed(npz_path(out/'metric_vectors.npz'),values=np.column_stack([metrics[k] for k in basekeys]),singular_values=s)
    np.savez_compressed(npz_path(out/'sorting_scores.npz'),**orders)
    save(out/'metric_axes.json',dict(keys=basekeys,original_axis='Zero-based descending-singular-value component rank'))
    names=list(orders)[:order_limit] if order_limit else list(orders)
    summaries=[]
    for oi,ordername in enumerate(names):
        path=out/ordername; path.mkdir(exist_ok=True)
        if (path/'statistics.csv').exists() and (path/'rank_curves.png').exists() and (path/'all_metrics.html').exists() and (path/'group.json').exists() and read(path/'group.json').get('version')==VERSION:
            with (path/'statistics.csv').open() as f:
                rows=list(csv.DictReader(f))
            # Aggregate reads the CSV directly; completed groups are safe to reuse.
            summaries.append(dict(order=ordername,metrics=len(rows))); continue
        current=dict(metrics); keys=anchors.get(site+'/'+ordername,[])
        for rep in ('raw','stable','projection'):
            values=profiles[rep][keys].sum(0).cpu().numpy() if keys else np.zeros(len(s))
            put(current,rep+'_crossfit_anchor12_mass',values,rep+': mass in top-score anchor clusters selected from even layers','share','crossfit_anchors')
        stats,curve=statistic_scan(orders[ordername],current,device,permutations)
        for row in stats: row['confirmation_layer']=bool(layer%2)
        with (path/'statistics.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(stats[0])); writer.writeheader(); writer.writerows(stats)
        with (path/'curve_bins.csv').open('w') as f:
            writer=csv.writer(f); writer.writerow(['metric','rank_percentile','bin_mean','all_direction_mean','enrichment'])
            for j,key in enumerate(curve['keys']):
                overall=float(np.mean(current[key]))
                for b,x in enumerate(curve['bin_rank_percent']):
                    enrichment=curve['enrichment'][b,j]
                    writer.writerow([key,x,curve['mean'][b,j],overall,enrichment if np.isfinite(enrichment) else ''])
        save(path/'group.json',dict(version=VERSION,permutations=permutations,model=name,layer=layer,module=site,order=ordername,definition=definitions[ordername],directions=len(s),metrics=len(current),
           layer_role='confirmation' if layer%2 else 'discovery',anchor_clusters=keys,score_tie_fraction=1-len(np.unique(orders[ordername]))/len(s),
           primary_question='Do score-high directions have higher cluster-level proportions?',inference='199 whole-block rank permutations; BH only across metrics within this group. Broader scan is exploratory.'))
        plot_group(path,name,layer,site,ordername,definitions[ordername],curve,orders[ordername])
        write_metric_viewer(path,name,layer,site,ordername,definitions[ordername],curve,stats)
        summaries.append(dict(order=ordername,metrics=len(stats)))
        save(OUT/'status.json',dict(state='scanning',model=name,layer=layer,module=site,order=ordername,completed_orders=len(summaries),orders=len(names),metric_count=len(current)))
        latest=dict(model=name,layer=layer,module=site,order=ordername,figure=str((path/'rank_curves.png').relative_to(OUT)),all_metrics=str((path/'all_metrics.html').relative_to(OUT)))
        save(OUT/'latest_group.json',latest)
        with (OUT/'completed_groups.jsonl').open('a') as stream: stream.write(json.dumps(latest)+'\n')
        save(OUT/'metric_catalog.json',CATALOG)
        if not (OUT/'metric_catalog.md').exists():
            catalog=['# Predefined metric catalog','','All metrics are exploratory candidates; diagnostics and amplitude metrics are not cluster proportions.','','| ID | Kind | Family | Meaning |','|---|---|---|---|']
            catalog.extend(f"| {key} | {v['kind']} | {v['family']} | {v['label']} |" for key,v in CATALOG.items())
            (OUT/'metric_catalog.md').write_text('\n'.join(catalog))
        print(name,layer,site,ordername,'complete',len(summaries),'/',len(names),'metrics',len(current),flush=True)
        if oi==0: report()
    save(out/'complete.json',dict(groups=len(summaries),orders=summaries)); report()
    del profiles,q; gc.collect(); torch.cuda.empty_cache()


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    groups=[]
    for model in MODELS:
        for path in sorted((OUT/model).glob('layer_*_proj/*/group.json')):
            if not (path.parent/'rank_curves.png').exists() or not (path.parent/'all_metrics.html').exists(): continue
            g=read(path); g['relative_path']=str(path.parent.relative_to(OUT)); groups.append(g)
    if groups:
        with (OUT/'figure_index.csv').open('w') as f:
            writer=csv.writer(f); writer.writerow(['model','layer','module','order','figure','all_metrics_viewer','statistics','raw_bin_values'])
            for g in groups:
                prefix=g['relative_path']; writer.writerow([g['model'],g['layer'],g['module'],g['order'],prefix+'/rank_curves.png',prefix+'/all_metrics.html',prefix+'/statistics.csv',prefix+'/curve_bins.csv'])
    state=read(OUT/'status.json') if (OUT/'status.json').exists() else {'state':'preparing'}
    lines=['# Cluster-level proportions versus DEU score rank','','## Current status','',f'`{state}`',f'Completed plot groups: **{len(groups)}**. [All figures and data paths](figure_index.csv). [Full metric catalog](metric_catalog.md). [Live completed-group index](completed_groups.jsonl) · [Latest completed group](latest_group.json).','',
      '## What is being tested','','Search for positive associations between DEU scoring and cluster concentration, token-list purity/alignment, fixed-input cluster mass, lexical rarity, numerical stability and cross-layer anchor reuse. This is a broad exploratory scan, not a claim that any high-scoring direction is more interpretable. Scores and cluster metrics are kept separate.','',
      '## Rankings and safeguards','',
      '- Static singular-value rank is distinct from task/input-dependent contribution rank. Cached scores include absolute/signed gradient-margin proxies, detector RMS, eight task means and eight representative cached inputs. The old cached Gram-SVD scores match native components by singular rank; spectrum mismatch and nearly degenerate gaps are recorded. Their gradients/positions differ from original direct-logit SCA.','- A new forward/backward pass uses the exact fixed brain-protection ARC input. Native saved singular vectors project its actual activations and margin gradients, avoiding cached-basis alignment. Record final-token and all-position first-order gradient contributions, detector/effector factors and (Down only) target-LM-head direct-logit SCA. These are sensitivity/readout scores, not measured ablation effects. Original clean accuracy and the full case are in each model\'s capture_complete.json.','- Input TF-IDF metrics refer to the existing fixed ARC query, even when a sorting order refers to another task/input. That pairing is explicitly a cross-context association, not proof of importance for the ordering input.','- Each metric is computed without multiplying by the sorting score. The final black-panel sorting-score control is tautological and excluded from candidate findings. Coefficient-square shares in an oblique basis are not physical explained energy. Orthogonal-control axes are mixtures, not pure clusters.','- All proportion-like curves show rank-bin mean divided by the overall metric mean: 1 is average, above 1 is enrichment. Raw bin means, top/bottom decile values, top 1/5/10/25% enrichment and total metric shares, middle-band values and Spearman rho are retained. Constant metrics are not evidence; no-variation statistics get p=1.','- Permute 20 whole rank blocks 199 times, preserving within-block structure. P values are one-sided permutation diagnostics for positive Spearman association; BH correction is only across metrics in the SAME plot group, not across this entire search. Block exchangeability and layer dependence limit formal inference.','- Leading-score anchor clusters are selected from even layers only. Odd layers are reserved for replication; discovery and confirmation roles are stored in every group. Shared cluster bases and correlated network layers are not independent experimental replicates. Cross-model consistency and stable/projection/seed controls are required before treating a trend as a useful candidate.','- The predefined catalog covers 175 metrics (including diagnostics/constant thresholds, not 175 independent claims). Every completed model/layer/module/order group immediately saves rank_curves.png, a self-contained all_metrics.html selector for all 175 metrics, definitions, all metric statistics and exact bin values. Raw per-direction metric/score arrays are centrally stored under ignored npz_artifacts. No language-model training occurs. The report and figure index update after each module.','',
      '## Model progress','','| Model | Completed score-order plots | Completed layer/module blocks |','|---|---:|---:|']
    for model in MODELS:
        ng=sum(g['model']==model for g in groups); complete=len(list((OUT/model).glob('layer_*_proj/complete.json')))
        lines.append(f'| {model} | {ng} | {complete} |')
    lines+=['','## Example figures','', '| Model | Layer | Module | Score order | Curves / all metrics |','|---|---:|---|---|---|']
    for g in groups[-36:]: lines.append(f"| {g['model']} | {g['layer']} | {g['module']} | {g['order']} | [PNG]({g['relative_path']}/rank_curves.png), [all metrics]({g['relative_path']}/all_metrics.html) |")
    lines+=['','## Candidate conclusions','','Conclusions are generated by the final aggregation after discovery-versus-confirmation and cross-model summaries are available. A positive within-group trend alone does not establish causal usefulness, a universal law, or a safe pruning criterion.','']
    (OUT/'report.md').write_text('\n'.join(lines))


def aggregate():
    """Select on even layers, evaluate odd layers, and retain every hypothesis."""
    catalog=read(OUT/'metric_catalog.json') if (OUT/'metric_catalog.json').exists() else {}
    records=[]
    for model in MODELS:
        for metadata in sorted((OUT/model).glob('layer_*_proj/*/group.json')):
            path=metadata.parent/'statistics.csv'
            if not path.exists() or not (path.parent/'rank_curves.png').exists() or not (path.parent/'all_metrics.html').exists(): continue
            g=read(metadata)
            with path.open() as f:
                for r in csv.DictReader(f):
                    records.append(dict(model=model,layer=g['layer'],module=g['module'],order=g['order'],metric=r['metric'],rho=float(r['rho']),top=float(r['top10_mean']),bottom=float(r['bottom10_mean']),q=float(r['q_within_group_metrics']),role=g['layer_role']))
    grouped=defaultdict(list)
    for r in records: grouped[(r['model'],r['module'],r['order'],r['metric'])].append(r)
    summaries=[]
    for key,rows in grouped.items():
        discovery=[r for r in rows if r['role']=='discovery']; confirmation=[r for r in rows if r['role']=='confirmation']
        if not discovery: continue
        summaries.append(dict(model=key[0],module=key[1],order=key[2],metric=key[3],discovery_layers=len(discovery),confirmation_layers=len(confirmation),
            discovery_top_mean=float(np.mean([r['top'] for r in discovery])),discovery_bottom_mean=float(np.mean([r['bottom'] for r in discovery])),discovery_median_rho=float(np.median([r['rho'] for r in discovery])),confirmation_median_rho=float(np.median([r['rho'] for r in confirmation])) if confirmation else None,
            confirmation_positive_fraction=float(np.mean([r['rho']>0 for r in confirmation])) if confirmation else None,
            confirmation_top_mean=float(np.mean([r['top'] for r in confirmation])) if confirmation else None,
            confirmation_bottom_mean=float(np.mean([r['bottom'] for r in confirmation])) if confirmation else None,
            confirmation_q05_fraction=float(np.mean([r['q']<.05 and r['rho']>0 for r in confirmation])) if confirmation else None))
    if summaries:
        with (OUT/'all_hypothesis_summaries.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    consensus=defaultdict(list)
    for r in summaries: consensus[(r['module'],r['order'],r['metric'])].append(r)
    candidates=[]
    for key,rows in consensus.items():
        if len(rows)!=3 or any(r['confirmation_layers']==0 for r in rows): continue
        # Candidate gating is descriptive, explicitly not an adjusted global significance claim.
        if all(r['discovery_median_rho']>.1 for r in rows):
            candidates.append(dict(kind=catalog.get(key[2],{}).get('kind','unknown'),family=catalog.get(key[2],{}).get('family','unknown'),module=key[0],order=key[1],metric=key[2],worst_discovery_rho=min(r['discovery_median_rho'] for r in rows),worst_confirmation_rho=min(r['confirmation_median_rho'] for r in rows),
                all_models_confirmation_positive=all(r['confirmation_median_rho']>0 for r in rows),minimum_confirmation_top_bottom_ratio=min(r['confirmation_top_mean']/max(r['confirmation_bottom_mean'],1e-30) for r in rows),models=rows))
    candidates.sort(key=lambda r:-r['worst_discovery_rho'])
    save(OUT/'cross_model_candidates.json',candidates)
    report()
    text=(OUT/'report.md').read_text(); text+='\n## Cross-model candidates selected on even layers\n\n'
    text+='These candidates require discovery median rho >0.10 in all models; they are ranked ONLY by the weakest discovery rho. Confirmation is evaluated separately, without choosing a winner by confirmation. Consult the complete CSV for negative and null results.\n\n'
    text+='| Kind / family | Module | Order | Metric | Worst discovery rho | Worst odd-layer rho | Minimum odd-layer top/bottom ratio | Odd-layer positive in all models |\n|---|---|---|---|---:|---:|---:|---|\n'
    for r in candidates[:50]: text+=f"| {r['kind']} / {r['family']} | {r['module']} | {r['order']} | {r['metric']} | {r['worst_discovery_rho']:.3f} | {r['worst_confirmation_rho']:.3f} | {r['minimum_confirmation_top_bottom_ratio']:.3f} | {r['all_models_confirmation_positive']} |\n"
    (OUT/'report.md').write_text(text)


def self_test():
    score=np.linspace(10,0,200); metrics={'increasing_with_score':score/10,'decreasing_with_score':1-score/10,'constant':np.ones(200)}
    rows,_=statistic_scan(score,metrics,torch.device('cuda'),99); by={r['metric']:r for r in rows}
    assert by['increasing_with_score']['rho']>.99 and by['decreasing_with_score']['rho']<-.99
    assert by['constant']['p_block_shuffle']==1
    assert by['increasing_with_score']['p_block_shuffle']<=.02
    print('Positive / negative / constant trend controls passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=OUT); parser.add_argument('--model',choices=MODELS); parser.add_argument('--capture-only',action='store_true'); parser.add_argument('--report',action='store_true'); parser.add_argument('--aggregate',action='store_true'); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--limit-layers',type=int); parser.add_argument('--limit-orders',type=int); parser.add_argument('--permutations',type=int,default=199); args=parser.parse_args()
    OUT=args.out
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    if args.self_test: self_test()
    elif args.report: report()
    elif args.aggregate: aggregate()
    elif args.capture_only: capture_fixed_input(args.model)
    else:
        models=[args.model] if args.model else MODELS; contexts={}; anchors={}
        for model in models:
            capture_fixed_input(model); contexts[model]=model_context(model); anchors[model]=precompute_anchors(model,contexts[model],args.limit_layers)
        maxlayers=max(len(read(BASE/m/'summary.json'))//2 for m in models)
        if args.limit_layers: maxlayers=min(maxlayers,args.limit_layers)
        for layer in range(maxlayers):
            for model in models:
                total=len(read(BASE/model/'summary.json'))//2
                if layer>=total: continue
                for site in ('up_proj','down_proj'): scan_module(model,layer,site,contexts[model],anchors[model],torch.device('cuda'),args.permutations,args.limit_orders)
        save(OUT/'status.json',dict(state='complete')); aggregate(); (OUT/'report_complete').touch()
