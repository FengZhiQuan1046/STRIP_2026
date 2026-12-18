#!/usr/bin/env python3
"""Input-token projection onto native SVD axes. No clustering and no sigma weighting."""
import argparse,csv,gc,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
from safetensors import safe_open
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from deu_circuits import MODELS,TASKS,save
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide
import scan_cluster_rank_patterns as native_scores
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=ROOT/'preliminary/results/20261208_225657_token_cluster_basis_v1' # ONLY directions/singular_values are read.
CASES=ROOT/'preliminary/results/20261208_001139_deu_dependency_mechanisms_v1'
OUT=ROOT/'preliminary/results/20261209_150633_input_token_projection_v1'
STOP=set(ENGLISH_STOP_WORDS)|{'does','did','doing','was','were','is','are','am','has','have','had','having','being'}

def read(p): return json.loads(p.read_text())
def bh(p):
    p=np.asarray(p); order=np.argsort(p); q=np.empty(len(p)); q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1); return q

def decoded_doc(tok,row):
    ids=row['input_ids']; text=tok.decode(ids,clean_up_tokenization_spaces=False,skip_special_tokens=False)
    encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    if encoded['input_ids']==ids: offsets=encoded['offset_mapping']
    else:
        original=tok(row['prompt'],add_special_tokens=False,return_offsets_mapping=True)
        assert original['input_ids'][-len(ids):]==ids, 'Cannot align actual input token offsets'
        offsets=original['offset_mapping'][-len(ids):]; start=offsets[0][0]; text=row['prompt'][start:]
        offsets=[(a-start,b-start) for a,b in offsets]
    spans=[(m.group().casefold(),m.start(),m.end()) for m in re.finditer(r'[A-Za-z]{3,}',text) if m.group().casefold() not in STOP]
    return dict(id=row['id'],task=row['task'],split=row['split'],input_ids=ids,text=text,offsets=offsets,words=[w for w,a,b in spans],word_spans=spans,
                token_strings=[tok.decode([i],clean_up_tokenization_spaces=False) for i in ids])

def prepare_docs(name,tok):
    rows=read(CASES/name/'cases.json'); train=[]; test=[]
    for task in TASKS:
        train += [r for r in rows if r['task']==task and r['split']=='train'][:16]
        test += [r for r in rows if r['task']==task and r['split']=='test'][:16]
    assert len(train)==128 and len(test)==128
    background=[decoded_doc(tok,r) for r in train]; docs=[decoded_doc(tok,r) for r in test]
    word_df=Counter(w for d in background for w in set(d['words']))
    token_df=np.zeros(len(tok),np.int32)
    for d in background: token_df[np.unique(d['input_ids'])]+=1
    for d in docs:
        counts=Counter(d['words']); score={w:counts[w]/max(sum(counts.values()),1)*(1+np.log((len(background)+1)/(word_df[w]+1))) for w in counts}
        ordered=sorted(score,key=lambda w:(-score[w],w)); cutoff=score[ordered[min(4,len(ordered)-1)]] if ordered else float('inf')
        key_words=[w for w in ordered if score[w]>=cutoff-1e-14]
        weights=np.zeros(len(d['input_ids']),float)
        for word,a,b in d['word_spans']:
            if word not in key_words: continue
            overlap=np.array([max(0,min(b,v)-max(a,u)) for u,v in d['offsets']],float)
            if overlap.sum(): weights+=score[word]/counts[word]*overlap/overlap.sum()
        valid=np.array([i not in tok.all_special_ids for i in d['input_ids']])
        weights[~valid]=0
        if weights.sum(): weights/=weights.sum()
        tcount=Counter(i for i,v in zip(d['input_ids'],valid) if v)
        tscore={i:count*(1+np.log((129)/(token_df[i]+1))) for i,count in tcount.items()}
        ordered_ids=sorted(tscore,key=lambda i:(-tscore[i],i)); tcut=tscore[ordered_ids[min(4,len(ordered_ids)-1)]] if ordered_ids else float('inf')
        key_ids=[i for i in ordered_ids if tscore[i]>=tcut-1e-14]
        bpe=np.array([tscore[i]/tcount[i] if i in key_ids else 0 for i in d['input_ids']],float)
        if bpe.sum(): bpe/=bpe.sum()
        d.update(key_words=key_words,word_tfidf=score,key_position_weights=weights.tolist(),key_bpe_ids=key_ids,bpe_position_weights=bpe.tolist(),valid_positions=valid.tolist())
    fixed=read(BASE/'input_tfidf/fixed_case.json'); fixed_index=next(i for i,d in enumerate(docs) if d['id']==fixed['id'] and d['task']==fixed['task'])
    return docs,background,token_df,fixed_index

def load_weight(snapshot,key,config):
    index=snapshot/'model.safetensors.index.json'
    mapping=read(index)['weight_map'] if index.exists() else None
    if mapping and key not in mapping:
        if key=='lm_head.weight' and config.get('tie_word_embeddings'): key='model.embed_tokens.weight'
        else: raise KeyError(key)
    path=snapshot/mapping[key] if mapping else snapshot/'model.safetensors'
    with safe_open(path,framework='pt',device='cpu') as f: weight=f.get_tensor(key)
    return weight

@torch.inference_mode()
def prepare_dictionary(name,source,tok,device):
    out=OUT/name; (out/source).mkdir(parents=True,exist_ok=True); meta=read(BASE/name/'metadata.json')
    snapshot=Path(snapshot_download('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True)); config=read(snapshot/'config.json')
    key='model.embed_tokens.weight' if source=='input_embedding' else 'lm_head.weight'
    weight=load_weight(snapshot,key,config).to(device=device,dtype=torch.float32)
    n=min(len(tok),len(weight)); valid=np.array([i for i in range(n) if i not in tok.all_special_ids],np.int64)
    norms=weight.norm(dim=1).clamp_min(1e-12); valid=valid[norms[torch.tensor(valid,device=device)].cpu().numpy()>1e-10]
    covariance=npz_path(out/source/'vocabulary_geometry.npz')
    if covariance.exists():
        with np.load(covariance) as z:
            assert np.array_equal(valid,z['vocabulary_ids'])
            mean=torch.tensor(z['mean'],device=device); centered_norms=torch.tensor(z['centered_norms'],device=device)
            grams={k:torch.tensor(z['gram_'+k],device=device) for k in ('raw','unit','centered_unit')}
    else:
        mean=weight[torch.tensor(valid,device=device)].mean(0)
        centered_norms=(weight-mean).norm(dim=1).clamp_min(1e-12)
        grams={k:torch.zeros(weight.shape[1],weight.shape[1],device=device) for k in ('raw','unit','centered_unit')}
        for chunk in np.array_split(valid,max(1,(len(valid)+1023)//1024)):
            ids=torch.tensor(chunk,device=device); a=weight[ids]; b=a/norms[ids,None]; c=(a-mean)/centered_norms[ids,None]
            for label,x in [('raw',a),('unit',b),('centered_unit',c)]: grams[label].add_(x.T@x)
        for g in grams.values(): g/=len(valid)
        np.savez_compressed(covariance,mean=mean.cpu().numpy(),norms=norms.cpu().numpy(),centered_norms=centered_norms.cpu().numpy(),vocabulary_ids=valid,**{'gram_'+k:v.cpu().numpy() for k,v in grams.items()})
    return dict(weight=weight,norms=norms,centered_norms=centered_norms,mean=mean,grams=grams,valid=valid,tied=bool(config.get('tie_word_embeddings')),revision=meta['revision'])

def token_class(text):
    s=text.strip()
    if s.isascii() and s.isalpha(): return 'alphabetic_space' if text.startswith(' ') else 'alphabetic'
    if s.isdigit(): return 'numeric'
    if s.isascii(): return 'punctuation_or_space'
    return 'non_ascii'

def sampling_and_weights(docs,fixed_index,tok,token_df,valid,null_sets=199):
    fixed=docs[fixed_index]; fixed_ids=set(fixed['input_ids']); keys=defaultdict(float)
    for i,w in zip(fixed['input_ids'],fixed['key_position_weights']):
        if w: keys[i]+=w
    keyids=sorted(keys); keyweights=np.array([keys[i] for i in keyids]); pools=defaultdict(list)
    labels={}
    for i in valid:
        text=tok.decode([int(i)],clean_up_tokenization_spaces=False); kind=token_class(text); band=int(np.floor(np.log2(1+token_df[i])))
        labels[int(i)]=(kind,band)
        if i not in fixed_ids: pools[kind,band].append(int(i))
    rng=np.random.default_rng(1729); random_sets=[]; fallback=0
    for _ in range(null_sets):
        chosen=[]
        for token in keyids:
            kind,band=labels[token]; pool=pools[kind,band]; available=[i for i in pool if i not in chosen]
            if not available:
                available=[int(i) for i in valid if labels[int(i)][0]==kind and i not in chosen and i not in fixed_ids]; fallback+=1
            chosen.append(int(rng.choice(available)))
        random_sets.append(chosen)
    union=sorted(set(i for d in docs for i in d['input_ids'] if i in labels)|set(i for group in random_sets for i in group)); index={token:i for i,token in enumerate(union)}
    weights={key:np.zeros((len(docs),len(union)),np.float32) for key in ('all','unique','key','bpe_key')}
    for j,d in enumerate(docs):
        good=[i for i,v in zip(d['input_ids'],d['valid_positions']) if v]; count=Counter(good)
        for token,n in count.items(): weights['all'][j,index[token]]=n/len(good); weights['unique'][j,index[token]]=1/len(count)
        for token,w in zip(d['input_ids'],d['key_position_weights']):
            if token in index: weights['key'][j,index[token]]+=w
        for token,w in zip(d['input_ids'],d['bpe_position_weights']):
            if token in index: weights['bpe_key'][j,index[token]]+=w
    null=np.zeros((null_sets,len(union)),np.float32)
    for j,group in enumerate(random_sets):
        for token,w in zip(group,keyweights): null[j,index[token]]+=w
    return dict(union=np.array(union),index=index,weights=weights,null_weights=null,random_sets=random_sets,key_token_ids=keyids,key_token_weights=keyweights,fallbacks=fallback)

def bin_sum(y,order): return np.stack([y[...,ids].sum(-1) for ids in np.array_split(order,20)],-1)
def bin_mean(y,order): return np.stack([y[...,ids].mean(-1) for ids in np.array_split(order,20)],-1)

@torch.inference_mode()
def project(dictionary,sampling,q,device):
    union=torch.tensor(sampling['union'],device=device); vectors=dictionary['weight'][union]
    raw=vectors@q; unit=raw/dictionary['norms'][union,None]
    mean_projection=dictionary['mean']@q; centered=(raw-mean_projection)/dictionary['centered_norms'][union,None]
    weights={k:torch.tensor(w,device=device) for k,w in sampling['weights'].items()}
    u2=unit.square(); c2=centered.square(); r2=raw.square()
    features={k+'_energy':(w@u2).cpu().numpy() for k,w in weights.items()}
    features.update(centered_all_energy=(weights['all']@c2).cpu().numpy(),centered_key_energy=(weights['key']@c2).cpu().numpy(),
        raw_all_rms=(weights['all']@r2).sqrt().cpu().numpy(),raw_key_rms=(weights['key']@r2).sqrt().cpu().numpy())
    vocab={k:(q*(g@q)).sum(0).clamp_min(1e-20).cpu().numpy() for k,g in dictionary['grams'].items()}
    for key in ('all','unique','key','bpe_key'): features[key+'_enrichment']=features[key+'_energy']/vocab['unit'][None,:]
    features['centered_key_enrichment']=features['centered_key_energy']/vocab['centered_unit'][None,:]
    null=(torch.tensor(sampling['null_weights'],device=device)@u2).cpu().numpy()
    error=float(np.max(abs(features['all_energy'].sum(1)-1)))
    if error>1e-3: raise RuntimeError(f'Unit-token energy does not sum to one: {error}')
    return features,vocab,raw.cpu().numpy(),unit.cpu().numpy(),null,mean_projection.cpu().numpy(),error


def statistics(features,score,docs,device,selected=None):
    ids=np.arange(len(docs)) if selected is None else np.array(selected)
    metrics=['all_energy','unique_energy','key_energy','bpe_key_energy','all_enrichment','key_enrichment','centered_key_enrichment']
    vectors=np.concatenate([features[k][ids].T for k in metrics],1); order=np.argsort(-score,kind='stable'); n=len(order)
    ranks=rankdata(vectors,axis=0); ranks-=ranks.mean(0); norm=np.linalg.norm(ranks,axis=0); valid=norm>1e-12; ranks/=norm.clip(1e-30)
    x=rankdata(score); x-=x.mean(); x/=max(np.linalg.norm(x),1e-30); rho=x@ranks
    ordered=ranks[order]; xx=x[order]; blocks=np.array_split(np.arange(n),20); rng=np.random.default_rng(43); weights=np.zeros((199,n),np.float32)
    for i in range(199):
        perm=np.concatenate([blocks[j] for j in rng.permutation(20)]); weights[i,perm]=xx
    null=(torch.tensor(weights,device=device)@torch.tensor(ordered,device=device,dtype=torch.float32)).cpu().numpy()
    p=(1+(null>=rho[None,:]-1e-8).sum(0))/200; p[~valid]=1; q=bh(p); rows=[]
    for m,metric in enumerate(metrics):
        for j,caseid in enumerate(ids):
            v=features[metric][caseid]; a=v[order[:max(1,n//10)]].mean(); b=v[order[-max(1,n//10):]].mean(); col=m*len(ids)+j
            supported=bool(sampling_key_supported(docs[caseid],metric))
            rows.append(dict(task=docs[caseid]['task'],case_id=docs[caseid]['id'],metric=metric,rho=float(rho[col]) if supported else None,
                p_block_shuffle=float(p[col]) if supported else None,q_within_group=float(q[col]) if supported else None,
                head10_mean=float(a),tail10_mean=float(b),head_tail_ratio=float(a/b) if b>1e-20 else None,
                head10_total_energy=float(v[order[:max(1,n//10)]].sum()) if metric.endswith('_energy') else None,
                key_supported=supported))
    return rows

def sampling_key_supported(doc,metric):
    if metric.startswith('key') or metric.startswith('centered_key'): return sum(doc['key_position_weights'])>0
    if metric.startswith('bpe_key'): return sum(doc['bpe_position_weights'])>0
    return True

def token_label(doc,pos):
    text=doc['token_strings'][pos].replace('\n','[nl]').replace('\t','[tab]')
    if text.startswith(' '): text='[sp]'+text.lstrip(' ')
    return f'p{pos}: '+text[:20]


def draw(path,name,source,layer,site,ranking,definition,score,features,vocab,raw,unit,null,sampling,docs,fixed_index):
    order=np.argsort(-score,kind='stable'); x=(np.arange(20)+.5)*5; d=len(order); f=fixed_index; doc=docs[f]
    fig,axes=plt.subplots(3,2,figsize=(18,13)); ax=axes.ravel()
    for key,label in [('all','All input positions'),('unique','Unique input token IDs'),('key','TF-IDF word pieces'),('bpe_key','TF-IDF BPE IDs')]:
        ax[0].plot(x,bin_sum(features[key+'_energy'][f],order),marker='.',label=label)
    ax[0].plot(x,bin_sum(vocab['unit'],order),'k--',label='All-vocabulary reference'); ax[0].axhline(.05,color='gray',ls=':',label='Isotropic 5% baseline')
    ax[0].set(title='Fraction of unit-token embedding energy in each rank bin',ylabel='Energy share in a 5%-of-directions bin')
    vb=bin_sum(vocab['unit'],order)
    for key,label in [('all','All input positions'),('key','TF-IDF word pieces'),('bpe_key','TF-IDF BPE IDs')]: ax[1].plot(x,bin_sum(features[key+'_energy'][f],order)/vb,marker='.',label=label)
    ax[1].axhline(1,color='gray',ls=':'); ax[1].set(title='Input specificity after vocabulary geometry control',ylabel='Input-bin energy / vocabulary-bin energy')
    for key,label in [('raw_all_rms','All input positions'),('raw_key_rms','TF-IDF word pieces')]: ax[2].plot(x,bin_mean(features[key][f],order),marker='.',label=label)
    ax[2].plot(x,bin_mean(np.sqrt(vocab['raw']),order),'k--',label='Vocabulary RMS'); ax[2].set(title='Unnormalized token-vector dot products',ylabel='Mean within-bin RMS dot product')
    center=bin_sum(vocab['centered_unit'],order)
    for key,label in [('centered_all_energy','All input positions'),('centered_key_energy','TF-IDF word pieces')]: ax[3].plot(x,bin_sum(features[key][f],order)/center,marker='.',label=label)
    ax[3].axhline(1,color='gray',ls=':'); ax[3].set(title='Remove global token-vector mean, then normalize',ylabel='Centered input-bin / vocabulary-bin energy')
    positions=[i for i,w in enumerate(doc['key_position_weights']) if w>0][:20]
    indices=[sampling['index'][doc['input_ids'][i]] for i in positions]
    matrix=bin_sum(unit[indices]**2,order)
    im=ax[4].imshow(matrix,aspect='auto',cmap='magma',extent=(0,100,len(positions)-.5,-.5))
    ax[4].set_yticks(range(len(positions)),[token_label(doc,i) for i in positions],fontsize=7)
    ax[4].set(title='Actual key-token positions: direct squared projection',ylabel='Input position and decoded BPE token')
    fig.colorbar(im,ax=ax[4],label='Per-token unit-vector energy in rank bin',use_gridspec=False)
    nb=bin_sum(null,order)/vb[None,:]; low,high=np.quantile(nb,[.025,.975],axis=0)
    ax[5].fill_between(x,low,high,color='gray',alpha=.25,label='199 matched random sets: central 95% range')
    ax[5].plot(x,nb.mean(0),'k--',label='Matched random-set mean')
    ax[5].plot(x,bin_sum(features['key_energy'][f],order)/vb,marker='o',label='Actual TF-IDF key-word pieces')
    ax[5].axhline(1,color='gray',ls=':'); ax[5].set(title='Control for key-set size, weights, token type and frequency',ylabel='Key-bin energy / vocabulary-bin energy')
    for i,a in enumerate(ax):
        a.set_xlim(0,100); a.set_xlabel('DEU score-rank percentile (0 = highest score)')
        if i!=4: a.legend(fontsize=7)
    fig.suptitle(f'{name} | layer {layer} | {site} | token vectors: {source}\nRanking: {ranking}',fontsize=13)
    add_reading_guide(fig,[
        'Fixed input: Which body system protects the brain from getting bumped? Full prompt, options and token offsets are saved in inputs.json.',
        'Ranking definition: '+definition[:160],
        'Every primary projection uses unit SVD directions WITHOUT multiplying by singular values. Energy is squared cosine; all directions sum to about 1.',
        'Upper-left Y is a BIN TOTAL, not a per-direction average: 20 rank bins sum to 1 for each curve. A left-to-right decline supports earlier energy concentration.',
        'Upper-right and middle-right divide by the whole-vocabulary reference. A flat ratio with declining raw energy indicates shared geometry, not input specificity.',
        'Keys are top-five content-word TF-IDF items plus cutoff ties; all overlapping BPE pieces are included. BPE-ID TF-IDF is a separate sensitivity control.',
        'All-position versus unique-token curves check repetition. Centered curves check common embedding directions. The heatmap labels real input token positions.',
        'Random sets preserve key-set count/weights and match token class plus background-document-frequency bins. The shaded range is a null envelope, not a confidence interval.',
        'These are static token-vector projections, not contextual activations, causal necessity or proof of semantic interpretability. Negative and flat results are retained.'
    ])
    fig.savefig(path/'fixed_input_projection.png',dpi=145); plt.close(fig)
    # A separate simple chart gives one curve per actual keyword, rather than averaging all keywords together.
    fig,a=plt.subplots(figsize=(14,5))
    for word in doc['key_words'][:10]:
        weights=np.zeros(len(sampling['union']))
        occurrences=[(u,v) for w,u,v in doc['word_spans'] if w==word]
        for start,end in occurrences:
            overlap=np.array([max(0,min(end,b)-max(start,u)) for u,b in doc['offsets']],float)
            if overlap.sum():
                for token,value in zip(doc['input_ids'],overlap/overlap.sum()):
                    if value: weights[sampling['index'][token]]+=value/len(occurrences)
        nz=np.flatnonzero(weights); energy=weights[nz]@(unit[nz]**2); a.plot(x,bin_sum(energy,order),marker='.',label=word)
    a.plot(x,vb,'k--',label='All-vocabulary reference'); a.axhline(.05,color='gray',ls=':')
    a.set(xlabel='DEU score-rank percentile (0 = highest score)',ylabel='Per-word token-piece energy in each 5% rank bin',title=f'{name} | L{layer} {site} | {source} | individual TF-IDF words')
    a.legend(fontsize=8,ncols=3)
    add_reading_guide(fig,['Each colored line is one selected INPUT WORD; its actual BPE pieces are averaged using character-overlap weights.',
        'Y is the total unweighted squared-cosine projection in each rank bin. Each word\'s 20 bins sum to approximately 1.',
        'A declining curve means earlier DEUs carry more of that word\'s token-vector energy. The dashed vocabulary curve checks whether this is input-specific.',
        'Word selection uses input text and background IDF only; no SVD projection, answer label or output logit selects the keywords.',
        'At most ten tied keywords are shown for readability; all selected words and raw projections are saved. This is not activation or causal importance.'])
    fig.savefig(path/'individual_key_word_curves.png',dpi=155); plt.close(fig)


def corpus_figure(path,features,vocab,docs,order,name,source,layer,site):
    x=(np.arange(20)+.5)*5; fig,axes=plt.subplots(1,2,figsize=(15,5))
    for task in TASKS:
        ids=[i for i,d in enumerate(docs) if d['task']==task]
        for a,key in zip(axes,['all_energy','key_energy']): a.plot(x,bin_sum(features[key][ids].mean(0),order),marker='.',label=task)
    for a in axes:
        a.plot(x,bin_sum(vocab['unit'],order),'k--',label='Vocabulary reference'); a.axhline(.05,color='gray',ls=':')
        a.set(xlabel='Singular-value rank percentile (0 = largest)',ylabel='Mean per-input energy in each 5% rank bin'); a.legend(fontsize=7,ncols=3)
    axes[0].set_title('All input positions: 16 test prompts per dataset'); axes[1].set_title('TF-IDF keyword pieces: same 16 prompts per dataset')
    fig.suptitle(f'{name} | layer {layer} | {site} | {source}: cross-input replication')
    add_reading_guide(fig,['Each dataset line averages 16 retained test inputs; no input is selected because its curve supports a decline.',
        'X is descending singular-value rank. Y is unit-token embedding energy summed over a 5% direction bin; all 20 bins sum to approximately 1.',
        'Left uses all non-special input positions; right uses per-input TF-IDF keyword pieces with independent text-only selection.',
        'The black dashed line is the vocabulary reference. Shared decline can reflect global geometry rather than task-specific token concentration.',
        'These curves reuse the earlier reasoning test cases and are descriptive replication, not a newly preregistered benchmark or pruning validation.'])
    fig.savefig(path/'corpus_projection_curves.png',dpi=155); plt.close(fig)


@torch.inference_mode()
def run(name,device,limit=None):
    out=OUT/name; out.mkdir(parents=True,exist_ok=True); meta=read(BASE/name/'metadata.json')
    tok=AutoTokenizer.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True)
    docs,background,token_df,fixed_index=prepare_docs(name,tok); save(out/'inputs.json',dict(fixed_index=fixed_index,documents=docs,background_ids=[d['id'] for d in background],key_policy='Top 5 content-word TF-IDF scores plus all cutoff ties; no clustering, no rank/answer-based selection'))
    sources=['input_embedding']; snapshot=Path(snapshot_download('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True)); config=read(snapshot/'config.json')
    if not config.get('tie_word_embeddings'): sources.append('lm_head')
    summaries=[]; paths=sorted((BASE/name).glob('layer_*_proj'))
    if limit: paths=paths[:limit]
    for source in sources:
        save(out/'status.json',dict(state='preparing_dictionary',source=source))
        dictionary=prepare_dictionary(name,source,tok,device)
        sampling=sampling_and_weights(docs,fixed_index,tok,token_df,dictionary['valid'])
        save(out/source/'sampling.json',dict(union_token_ids=sampling['union'].tolist(),random_sets=sampling['random_sets'],key_token_ids=sampling['key_token_ids'],key_token_weights=sampling['key_token_weights'].tolist(),matching_fallbacks=sampling['fallbacks']))
        for path in paths:
            layer=int(path.name.split('_')[1]); site='_'.join(path.name.split('_')[2:])
            if source=='lm_head' and site!='down_proj': continue
            target=out/f'layer_{layer:02d}_{site}'/source; target.mkdir(parents=True,exist_ok=True)
            with np.load(npz_path(path/'coordinates.npz')) as z: q=torch.tensor(z['directions'],device=device); singular=z['singular_values'].copy()
            features,vocab,raw,unit,null,mean_projection,error=project(dictionary,sampling,q,device)
            np.savez_compressed(npz_path(target/'raw_direct_projection.npz'),raw_projections=raw,mean_projection=mean_projection,
                token_ids=sampling['union'],token_norms=dictionary['norms'][torch.tensor(sampling['union'],device=device)].cpu().numpy(),centered_token_norms=dictionary['centered_norms'][torch.tensor(sampling['union'],device=device)].cpu().numpy(),singular_values=singular,
                **features,**{'vocabulary_'+k:v for k,v in vocab.items()})
            orders={'singular_value':singular}; definitions={'singular_value':'Descending singular value; projection magnitudes are NOT multiplied by that value.'}
            extra,edef,audit=native_scores.native_input_orders(name,layer,site,q,torch.tensor(singular,device=device),device)
            orders['fixed_input_native_gradient_abs_all']=extra['fixed_input_gradient_abs_all_positions']; definitions['fixed_input_native_gradient_abs_all']=edef['fixed_input_gradient_abs_all_positions']
            if site=='down_proj': orders['fixed_input_direct_logit_sca_abs']=extra['fixed_input_down_direct_sca_abs']; definitions['fixed_input_direct_logit_sca_abs']=edef['fixed_input_down_direct_sca_abs']
            for ranking,score in orders.items():
                group=target/ranking; group.mkdir(exist_ok=True)
                stats=statistics(features,score,docs,device,None if ranking=='singular_value' else [fixed_index])
                with (group/'statistics.csv').open('w') as f:
                    writer=csv.DictWriter(f,fieldnames=list(stats[0])); writer.writeheader(); writer.writerows(stats)
                draw(group,name,source,layer,site,ranking,definitions[ranking],score,features,vocab,raw,unit,null,sampling,docs,fixed_index)
                if ranking=='singular_value': corpus_figure(group,features,vocab,docs,np.argsort(-score,kind='stable'),name,source,layer,site)
                bins=np.array_split(np.argsort(-score,kind='stable'),20)
                with (group/'fixed_input_bins.csv').open('w') as f:
                    writer=csv.writer(f); writer.writerow(['rank_percentile','all_energy','unique_energy','key_energy','bpe_key_energy','vocabulary_energy','key_enrichment','matched_null_low','matched_null_mean','matched_null_high'])
                    vb=bin_sum(vocab['unit'],np.argsort(-score,kind='stable')); nb=bin_sum(null,np.argsort(-score,kind='stable'))/vb
                    for i,ids in enumerate(bins): writer.writerow([(i+.5)*5,*[float(features[key][fixed_index,ids].sum()) for key in ('all_energy','unique_energy','key_energy','bpe_key_energy')],vb[i],features['key_energy'][fixed_index,ids].sum()/vb[i],np.quantile(nb[:,i],.025),nb[:,i].mean(),np.quantile(nb[:,i],.975)])
                summary=dict(model=name,layer=layer,module=site,source=source,ranking=ranking,directions=len(singular),cases=len(docs) if ranking=='singular_value' else 1,
                    source_tied=dictionary['tied'],unit_energy_sum_max_error=error,native_contraction_error=audit,
                    statistics=[{key:value for key,value in r.items()} for r in stats],figure=str((group/'fixed_input_projection.png').relative_to(OUT)))
                save(group/'summary.json',summary); summaries.append(summary); save(out/'summary.json',summaries)
                save(OUT/'status.json',dict(state='plotting',model=name,source=source,layer=layer,module=site,ranking=ranking,completed_groups=len(summaries)))
                print(name,layer,site,source,ranking,'complete',flush=True); report()
            del q,raw,unit,features; gc.collect(); torch.cuda.empty_cache()
        del dictionary; gc.collect(); torch.cuda.empty_cache()
    save(out/'status.json',dict(state='complete',groups=len(summaries))); model_overview(name); report()


def model_overview(name):
    out=OUT/name
    rankings=['singular_value','fixed_input_native_gradient_abs_all','fixed_input_direct_logit_sca_abs']
    fig,axes=plt.subplots(2,3,figsize=(18,9)); x=(np.arange(20)+.5)*5
    for col,ranking in enumerate(rankings):
        for site,color in [('up_proj','tab:blue'),('down_proj','tab:orange')]:
            paths=sorted(out.glob(f'layer_*_{site}/input_embedding/{ranking}/fixed_input_bins.csv'))
            if not paths: continue
            tables=[np.genfromtxt(path,delimiter=',',names=True) for path in paths]
            for row,metric in enumerate(['key_energy','key_enrichment']):
                y=np.array([table[metric] for table in tables]); low,high=np.quantile(y,[.1,.9],axis=0)
                axes[row,col].plot(x,y.mean(0),color=color,marker='.',label=f'{site}: mean of {len(paths)} layers')
                axes[row,col].fill_between(x,low,high,color=color,alpha=.15,label=f'{site}: 10th-90th layer percentiles')
        for row in range(2):
            a=axes[row,col]; a.axhline(.05 if row==0 else 1,color='gray',ls=':'); a.set_xlim(0,100)
            a.set(xlabel='Descending DEU score-rank percentile (0 = highest)',ylabel='Keyword energy per 5% rank bin' if row==0 else 'Keyword-bin / vocabulary-bin energy',title=ranking)
            if a.get_legend_handles_labels()[0]: a.legend(fontsize=7)
    fig.suptitle(f'{name}: fixed-input keyword projection across all completed layers')
    add_reading_guide(fig,[
        'Same fixed ARC brain-protection input in every panel. Input token embeddings are projected directly onto unit Up/Down SVD vectors; no clustering.',
        'Blue = Up detector; orange = Down effector. Lines average completed layers equally; shaded bands describe variation across layers, not confidence intervals.',
        'Top row: unit keyword-vector energy in each rank bin. Gray 0.05 is equal energy across 20 bins. No singular-value multiplication is applied.',
        'Bottom row: divide each layer bin by its full-vocabulary reference before averaging. Gray 1 means no input-specific enrichment.',
        'Columns use singular-value rank, fixed-input native gradient rank, and Down direct-logit SCA rank. The last column has no Up curve.',
        'A decline supports earlier geometric concentration only. Inspect individual layer and 128-input plots before claiming a general trend or pruning benefit.'
    ])
    fig.savefig(out/'rank_projection_overview.png',dpi=155); plt.close(fig)


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    state=read(OUT/'status.json') if (OUT/'status.json').exists() else {'state':'queued'}
    lines=['# Direct projection of input tokens onto native DEU directions','',f'Status: `{state}`','',
      '## Hypothesis, not an imposed curve','','Test whether later-ranked DEUs carry less input-token or keyword embedding energy. No clustering is performed or read. Existing cached singular vectors are reused; cluster assignments, centroids and oblique coordinates are not used. Flat and opposite trends remain results.','',
      r'$$a_{t,i}=\left(\frac{e_t}{\|e_t\|}\right)^T q_i,\quad E_i(x)=\sum_{t\in x}w_t a_{t,i}^2,\quad \sum_i E_i(x)\approx1.$$','',
      'q_i is a unit Up right singular vector or Down left singular vector. Primary projections are NOT multiplied by singular values or contribution scores. SVD rank and fixed-input native-gradient / Down direct-logit SCA ranks are displayed separately. Native scores are reused from the preceding exact-basis forward/backward capture for the same fixed brain-protection ARC input.','',
      '## Protocol','','- Three models: Qwen3-4B, 8B and 14B (the existing proxy for requested 13B), all layers and Up/Down. Load only safetensors embedding / LM-head tensors. Input embeddings are primary for both modules; add an LM-head sensitivity analysis for Down only when untied. Qwen3-4B shares the two matrices, while 8B/14B do not; tied weights are not counted as independent controls.','- Reuse 16 prior test inputs per each of eight reasoning datasets (128), plus their exact original token IDs and offsets. The fixed example is Which body system protects the brain from getting bumped? Background IDF uses 16 training prompts per dataset, excluding evaluation responses. These cases have been analyzed before; this is descriptive replication, not a new preregistered data split.','- Directly project EVERY non-special input position, including repeated tokens. Also average over unique IDs to control repetition. Select content words by ordinary word TF-IDF, top five plus all cutoff ties, then map every overlapping BPE piece by character offsets. Distribute a word\'s score across its occurrences/pieces before normalizing. A BPE-ID TF-IDF key set provides an alternative definition. No projection, rank, model answer or cluster selects the keywords.','- All input/key weights sum to one; do not compare unnormalized sums over unequal numbers of tokens. Orthogonal SVD axes make squared unit-token projections a physical energy partition, unlike oblique cluster-coefficient squares. Assert input energy sums to one within 1e-3.','- Vocabulary references average over every tokenizer non-special ID with nonzero vector norm. Compute full-vocabulary second moments, not a selected lexical subset. Enrichment divides input-bin energy by vocabulary-bin energy. A raw decline shared by the vocabulary is global geometry, not input specificity. Centered-and-renormalized vectors remove the global token-vector mean as a sensitivity control.','- Fixed-input keyword nulls use 199 random sets preserving unique-piece count and weights, matching decoded token class/leading-space status and background document-frequency bins. Exclude actual input tokens. Fallback counts and exact sets are saved. Null envelopes are not confidence intervals.','- Spearman associations use 199 whole-rank-block permutations and BH only across case/metric comparisons in the same group. Within-layer/model dependence and multiple groups limit formal significance. Singular-rank corpus plots include every retained case, not just examples that decline.','- Plot X is descending score-rank percentile, 0 = highest. Each point SUMS energy in a 5%-of-directions bin; 20 points sum to approximately one. RMS-dot panels have different units and are labeled. A downward trend supports earlier geometric concentration; it does not prove importance, causality or safe pruning.','- Raw projections on the union of observed/null token IDs, norms, vocabulary geometry, per-input energy vectors, matched sets, offsets and keywords are retained under central ignored NPZ storage. CSV/JSON/figures remain visible. No model or SAE training occurs.','','## Results and figure index','']
    allrows=[]
    for name in MODELS:
        out=OUT/name; summaries=read(out/'summary.json') if (out/'summary.json').exists() else []
        status=read(out/'status.json') if (out/'status.json').exists() else {'state':'queued'}
        lines += [f'### {name}','',f'Status: `{status}`. Completed groups: {len(summaries)}.','']
        if (out/'rank_projection_overview.png').exists(): lines += [f'[Across-layer overview]({name}/rank_projection_overview.png)', '']
        if summaries:
            fixed=read(out/'inputs.json'); d=fixed['documents'][fixed['fixed_index']]
            lines += ['Fixed-input keyword set: **'+', '.join(d['key_words'])+'**. All top-score ties are included.','',
                '| Layer | Module | Token-vector source | DEU order | Direct projection | Individual words | Corpus |','|---|---|---|---|---|---|---|']
        for s in summaries:
            prefix=str(Path(s['figure']).parent); corpus=f'[128 inputs]({prefix}/corpus_projection_curves.png)' if s['ranking']=='singular_value' else 'Fixed input only'
            lines.append(f"| {s['layer']} | {s['module']} | {s['source']} | {s['ranking']} | [figure]({s['figure']}) | [words]({prefix}/individual_key_word_curves.png) | {corpus} |")
            for metric in ['all_energy','key_energy','key_enrichment','centered_key_enrichment']:
                r=[x for x in s['statistics'] if x['metric']==metric and x['key_supported']]
                if r: allrows.append(dict(model=name,layer=s['layer'],module=s['module'],source=s['source'],ranking=s['ranking'],metric=metric,cases=len(r),median_rho=float(np.median([x['rho'] for x in r])),positive_fraction=float(np.mean([x['rho']>0 for x in r])),positive_q05_fraction=float(np.mean([x['rho']>0 and x['q_within_group']<.05 for x in r])),mean_head10_energy=float(np.mean([x['head10_total_energy'] for x in r])) if metric.endswith('_energy') else None))
        lines+=['']
    if allrows:
        with (OUT/'trend_summary.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(allrows[0])); writer.writeheader(); writer.writerows(allrows)
        lines+=['## Trend interpretation','','[All trend summaries](trend_summary.csv). Positive rho means earlier high-score directions have larger values. Check whether this persists for input/vocabulary enrichment and centered controls; raw energy decline alone is insufficient for an input-specific claim. No positive conclusion is presumed.','']
    (OUT/'report.md').write_text('\n'.join(lines))


def self_test():
    rng=np.random.default_rng(40); q=np.linalg.qr(rng.normal(size=(32,32)))[0]; x=rng.normal(size=(12,32)); x/=np.linalg.norm(x,axis=1,keepdims=True)
    energy=(x@q)**2; assert np.max(abs(energy.sum(1)-1))<1e-12
    assert np.allclose(energy,(-x@q)**2)
    bins=bin_sum(energy,np.arange(32)); assert np.allclose(bins.sum(1),1)
    print('Orthogonal energy partition / sign invariance / bin-sum controls passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--model',choices=MODELS); p.add_argument('--limit-modules',type=int); p.add_argument('--self-test',action='store_true'); p.add_argument('--report',action='store_true'); a=p.parse_args()
    OUT=a.out; OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test: self_test()
    elif a.report: report()
    else:
        for name in ([a.model] if a.model else MODELS): run(name,torch.device('cuda'),a.limit_modules)
        save(OUT/'status.json',dict(state='complete')); report(); (OUT/'report_complete').touch()
