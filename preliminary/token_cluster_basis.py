#!/usr/bin/env python3
"""Lexical token clusters as an oblique reference dictionary for native SVD directions."""
import argparse,csv,gc,hashlib,itertools,json,math,sys,unicodedata,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from core.npz_storage import npz_path
from deu_circuits import MODELS,save
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'preliminary/results/20261208_225657_token_cluster_basis_v1'
WORDNET=ROOT.parent/'cache/token_cluster_basis/wordnet.zip'

def read(p): return json.loads(p.read_text())
def clean_word(raw): return unicodedata.normalize('NFKC',raw).strip().casefold()
def lexical_tokens(tok):
    z=zipfile.ZipFile(WORDNET); words=defaultdict(list)
    for pos in ('noun','verb','adj','adv'):
        for line in z.read('wordnet/index.'+pos).decode().splitlines():
            if not line or line[0].isspace(): continue
            word=line.split()[0]
            if word.isascii() and word.isalpha() and 3<=len(word)<=24 and word not in ENGLISH_STOP_WORDS: words[word].append(pos)
    candidates=defaultdict(list)
    for i in range(len(tok)):
        raw=tok.decode([i]); word=clean_word(raw)
        if word in words and not any(c in raw for c in '\n\r\t'): candidates[word].append((i,raw))
    records=[]
    for word,variants in sorted(candidates.items()):
        token,raw=min(variants,key=lambda a:(not a[1].startswith(' '),a[1].lower()!=a[1],a[0]))
        records.append(dict(word=word,id=token,raw=raw,parts_of_speech=words[word],variant_ids=[i for i,s in variants]))
    return records

@torch.inference_mode()
def spherical_kmeans(x,k,seed,output,iterations):
    generator=torch.Generator(device=x.device).manual_seed(seed)
    initial=torch.randperm(len(x),generator=generator,device=x.device)[:k]
    centers=x[initial].clone(); previous=None; history=[]
    for iteration in range(iterations):
        labels=[]; similarity=[]
        for chunk in x.split(1024):
            value,index=(chunk@centers.T).max(1); labels.append(index); similarity.append(value)
        labels=torch.cat(labels); similarity=torch.cat(similarity)
        counts=torch.bincount(labels,minlength=k)
        empty=torch.where(counts==0)[0]
        # Preserve exactly k nonempty clusters; transfer poorly represented words from nonsingletons.
        if len(empty):
            order=similarity.argsort(); cursor=0
            for destination in empty.tolist():
                while counts[labels[order[cursor]]]<=1: cursor+=1
                point=order[cursor]; old=labels[point].item(); labels[point]=destination; counts[old]-=1; counts[destination]+=1; cursor+=1
        sums=torch.zeros_like(centers); sums.index_add_(0,labels,x)
        centers=torch.nn.functional.normalize(sums,dim=1)
        change=1. if previous is None else float((labels!=previous).float().mean())
        history.append(dict(iteration=iteration+1,changed_fraction=change,mean_cosine=float(similarity.mean()),empty_repaired=len(empty)))
        save(output/'clustering_status.json',dict(seed=seed,clusters=k,iteration=iteration+1,history=history))
        previous=labels.clone()
        print('clustering',seed,iteration+1,'changed',round(change,5),'empty',len(empty),flush=True)
        if iteration>=4 and change<.001: break
    counts=torch.bincount(labels,minlength=k)
    assert len(centers)==k and bool((counts>0).all())
    return centers,labels,counts,history

@torch.inference_mode()
def basis_factors(centers):
    b=centers.T.double(); u,s,vh=torch.linalg.svd(b,full_matrices=False,driver='gesvd')
    raw_inv=torch.where(s>s[0]*1e-10,1/s,torch.zeros_like(s))
    stable_inv=torch.where(s>s[0]*1e-4,1/s,torch.zeros_like(s))
    inverse=(vh.T*raw_inv)@u.T; stable=(vh.T*stable_inv)@u.T
    orthogonal=(u@vh).float()
    meta=dict(condition_number=float(s[0]/s[-1]),smallest_singular=float(s[-1]),largest_singular=float(s[0]),rank_at_1e_10=int((s>s[0]*1e-10).sum()),rank_at_1e_4=int((s>s[0]*1e-4).sum()),dimension=len(s),raw_rcond=1e-10,stable_rcond=1e-4)
    return dict(b=b,inverse=inverse,stable=stable,orthogonal=orthogonal,s=s,metadata=meta)

def cluster_records(x,centers,labels,words):
    result=[]; labels=labels.cpu().numpy()
    for i in range(len(centers)):
        members=np.where(labels==i)[0]
        ids=torch.tensor(members,device=x.device)
        order=(x[ids]@centers[i]).argsort(descending=True).cpu().numpy()
        result.append(dict(cluster=i,size=len(members),representatives=[words[members[j]]['word'] for j in order[:8]],members=[words[j] for j in members]))
    return result

@torch.inference_mode()
def native_directions(weight):
    matrix=weight.detach().float(); tall=matrix if matrix.shape[0]>=matrix.shape[1] else matrix.T.contiguous()
    left,s,right=torch.linalg.svd(tall,full_matrices=False,driver='gesvd'); q=right.T.contiguous()
    rng=torch.Generator(device=q.device).manual_seed(99); probe=torch.randn(q.shape[0],4,generator=rng,device=q.device)
    error=float((left@(s[:,None]*(q.T@probe))-tall@probe).norm()/(tall@probe).norm())
    if error>2e-4: raise RuntimeError(f'SVD reconstruction failed: {error}')
    del left,tall,matrix,right
    return q,s,error

def concentration(values):
    a=np.abs(values).astype(float); l1=a.sum(0).clip(1e-30); square=(a*a).sum(0).clip(1e-30)
    best=np.argmax(a,axis=0); order=np.partition(a,-2,axis=0); top=order[-1]; second=order[-2]
    share=top/l1; energy=top**2/square; ratio=top/second.clip(1e-30)
    p=a/l1
    return dict(top_cluster=best,top_l1_share=share,top_l2_share=energy,top_to_second=ratio,dominant=(share>=.5)&(ratio>=2),
                normalized_entropy=-(p*np.log(p.clip(1e-30))).sum(0)/np.log(len(a)))

def continuity(values,seed=701):
    signed=values.astype(float); signed/=np.linalg.norm(signed,axis=0,keepdims=True).clip(1e-30)
    a=np.abs(signed); gram=a.T@a; signed_gram=signed.T@signed
    observed=float(np.diag(gram,1).mean()); signed_observed=float(np.diag(signed_gram,1).mean())
    rng=np.random.default_rng(seed); d=a.shape[1]; null=[]; stratified=[]; signed_null=[]; signed_stratified=[]
    for repeat in range(100):
        order=rng.permutation(d)
        null.append(float(gram[order[:-1],order[1:]].mean())); signed_null.append(float(signed_gram[order[:-1],order[1:]].mean()))
        order=np.concatenate([rng.permutation(ids) for ids in np.array_split(np.arange(d),10)])
        stratified.append(float(gram[order[:-1],order[1:]].mean())); signed_stratified.append(float(signed_gram[order[:-1],order[1:]].mean()))
    top=max(2,d//10); middle=np.arange(d//4,3*d//4); nearest=gram[np.ix_(middle,np.arange(top))].max(1)
    dominant=np.argmax(np.abs(values),axis=0)
    return dict(adjacent_magnitude_cosine=observed,adjacent_signed_cosine=signed_observed,global_null_mean=float(np.mean(null)),global_null_ci95=np.quantile(null,[.025,.975]).tolist(),global_p=float((1+sum(v>=observed for v in null))/(1+len(null))),
        within_band_null_mean=float(np.mean(stratified)),within_band_null_ci95=np.quantile(stratified,[.025,.975]).tolist(),within_band_p=float((1+sum(v>=observed for v in stratified))/(1+len(stratified))),
        within_band_signed_null_mean=float(np.mean(signed_stratified)),within_band_signed_p=float((1+sum(v>=signed_observed for v in signed_stratified))/(1+len(signed_stratified))),
        adjacent_dominant_cluster_repeat=float((dominant[:-1]==dominant[1:]).mean()),middle_to_top_nearest_cosine_mean=float(nearest.mean()),
        global_null=null,within_band_null=stratified,signed_global_null=signed_null,signed_within_band_null=signed_stratified)

def key_cluster_test(values,keys,counts):
    a=np.abs(values).astype(float); a/=a.sum(0,keepdims=True).clip(1e-30)
    middle=np.arange(a.shape[1]//4,3*a.shape[1]//4)
    observed=float(a[keys][:,middle].sum(0).mean()); rng=np.random.default_rng(333)
    bins=np.floor(np.log2(np.maximum(counts,1))).astype(int); null=[]
    for _ in range(200):
        chosen=[]
        for key in keys:
            pool=np.where(bins==bins[key])[0]; pool=pool[~np.isin(pool,chosen)]
            if not len(pool): pool=np.setdiff1d(np.arange(len(counts)),chosen)
            chosen.append(int(rng.choice(pool)))
        null.append(float(a[chosen][:,middle].sum(0).mean()))
    return dict(middle_key_mass=observed,size_matched_null_mean=float(np.mean(null)),size_matched_null_ci95=np.quantile(null,[.025,.975]).tolist(),p=float((1+sum(v>=observed for v in null))/(1+len(null))),null=null)

def display_word(word): return '\n'.join(word[i:i+11] for i in range(0,len(word),11))

def sampled_ranks(d):
    return sorted(set([0,1,2,3]+[min(d-1,int(f*d)) for f in [.1,.2,.25,.35,.45,.5,.6,.7,.75,.85,.95]]+[d-1]))

def figures(out,site,layer,s,coeff,stable,topids,topscores,words,clusters,keys,stats):
    path=out/f'layer_{layer:02d}_{site}'; path.mkdir(exist_ok=True)
    d=coeff.shape[1]; ranks=sampled_ranks(d); top=10
    # Original-paper style: token rank on Y, singular-component rank on X, token text in every cell.
    for sign,si in [('positive',0),('negative',1)]:
        vals=topscores[si,ranks,:top].T*(1 if si==0 else -1)
        fig,ax=plt.subplots(figsize=(max(13,len(ranks)*.88),6))
        limit=max(float(np.max(abs(vals))),1e-8); im=ax.imshow(vals,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        for row in range(top):
            for col,rank in enumerate(ranks):
                token=words[int(topids[si,rank,row])]['word']; ax.text(col,row,display_word(token),ha='center',va='center',fontsize=6.5,color='white' if abs(vals[row,col])>.6*limit else 'black')
        ax.set_xticks(range(len(ranks)),ranks,rotation=45); ax.set_yticks(range(top),range(1,top+1))
        ax.set(xlabel='SVD direction rank (zero-based, descending singular value)',ylabel=f'{sign.capitalize()} token alignment rank (1 = strongest)',title=f'{site} layer {layer}: {sign} lexical-token readout')
        fig.colorbar(im,ax=ax,label='Signed alignment with normalized lexical embedding',use_gridspec=False)
        add_reading_guide(fig,['Columns are sampled SVD ranks, not all consecutive ranks; labels are the actual zero-based component IDs.',
            'Rows rank lexical tokens by positive or negative alignment. Each cell contains the token at that rank; line breaks are layout only.',
            'Colors show signed cosine alignment to centered, L2-normalized INPUT embeddings; red is positive and blue is negative.',
            'Tokens are English WordNet content-word candidates, not a complete multilingual vocabulary or guaranteed unambiguous concepts.',
            'The SVD sign is fixed by the lexical token with greatest absolute alignment. This plot is a static readout, not input-dependent attribution.'])
        fig.savefig(path/f'tokens_{sign}.png',dpi=160); plt.close(fig)
    c=coeff/np.max(abs(coeff),axis=0,keepdims=True).clip(1e-30)
    fig,ax=plt.subplots(figsize=(max(13,len(ranks)*.88),6))
    chosen=np.argsort(-abs(coeff[:,ranks]),axis=0)[:top]
    vals=np.take_along_axis(c[:,ranks],chosen,axis=0); im=ax.imshow(vals,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
    for row in range(top):
        for col in range(len(ranks)):
            cluster=int(chosen[row,col]); token=clusters[cluster]['representatives'][0]
            ax.text(col,row,f'{display_word(token)}\nC{cluster}',ha='center',va='center',fontsize=6.5,color='white' if abs(vals[row,col])>.6 else 'black')
    ax.set_xticks(range(len(ranks)),ranks,rotation=45); ax.set_yticks(range(top),range(1,top+1))
    ax.set(xlabel='SVD direction rank (descending singular value)',ylabel='Cluster coefficient rank by absolute magnitude',title=f'{site} layer {layer}: strongest cluster coordinates')
    fig.colorbar(im,ax=ax,label='Signed coefficient / largest absolute coefficient in that column',use_gridspec=False)
    add_reading_guide(fig,['Each column is one sampled SVD direction. Each row is the next strongest absolute cluster coefficient for that direction.',
        'Each cell names the cluster medoid-like representative word and its cluster ID. Full members are in clusters_seed17.json.',
        'Color is the signed oblique-basis coefficient, normalized within each column; it is NOT explained physical energy.',
        'Cluster centers are not orthogonal. Large coordinates may cancel; inspect basis condition, reconstruction error and stable-coordinate controls.',
        'A cluster is a lexical neighborhood, not an independently validated semantic feature. Low concentration does not mean uninformative.'])
    fig.savefig(path/'cluster_coordinates_tokens.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(14,7))
    mass=abs(coeff)/abs(coeff).sum(0,keepdims=True).clip(1e-30)
    im=axes[0].imshow(mass[keys],aspect='auto',origin='upper',extent=(-.5,d-.5,len(keys)-.5,-.5),cmap='magma')
    axes[0].set_yticks(range(len(keys)),[f'C{k}: {clusters[k]["representatives"][0]}' for k in keys],fontsize=8)
    axes[0].set(xlabel='SVD direction rank',ylabel='Key clusters selected from top-10% direction token lists',title='Do high-rank lexical neighborhoods persist into middle ranks?')
    fig.colorbar(im,ax=axes[0],label='Absolute coefficient share',use_gridspec=False)
    for ax in axes:
        ax.axvline(d*.1,color='cyan',ls=':',label='Top-10% boundary'); ax.axvspan(d*.25,d*.75,color='cyan',alpha=.1,label='Middle 25–75%')
    for values,label,color in [(coeff,'Raw coordinates','tab:blue'),(stable,'Truncated-inverse coordinates','tab:orange')]:
        a=abs(values); a/=a.sum(0,keepdims=True).clip(1e-30); y=a[keys].sum(0); width=max(3,d//50)
        axes[1].plot(np.arange(d),y,color=color,alpha=.2)
        smooth=np.convolve(y,np.ones(width)/width,mode='valid'); axes[1].plot(np.arange(len(smooth))+(width-1)/2,smooth,color=color,label=f'{label}: moving mean ({width} ranks)')
    axes[1].set(xlabel='SVD direction rank (zero-based)',ylabel='Total absolute coordinate share of key clusters'); axes[1].legend(fontsize=7)
    add_reading_guide(fig,['Key clusters are chosen ONLY from positive/negative top-token lists of the leading 10% of singular components.',
        'Upper X: full descending-singular-value rank sequence. Upper Y: fixed key clusters, labeled by representative tokens.',
        'Upper color: fraction of absolute oblique coordinates in that cluster. Cyan marks top-rank boundary and middle-rank band.',
        'Lower traces compare raw and truncated-inverse coordinate mass; faint traces are unsmoothed and solid traces are moving means.',
        'Rank continuity is tested against shuffled rank order, including permutations within 10 rank bands; smooth appearance alone is not evidence.',
        'Key-cluster middle-rank mass is also compared with size-matched random cluster sets; see continuity.json for null distributions.'])
    fig.savefig(path/'key_clusters_rank_continuity.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(14,5))
    signed=coeff[keys]/np.max(abs(coeff),axis=0,keepdims=True).clip(1e-30)
    im=ax.imshow(signed,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1,extent=(-.5,d-.5,len(keys)-.5,-.5))
    ax.set_yticks(range(len(keys)),[f"C{k}: {clusters[k]['representatives'][0]}" for k in keys],fontsize=8)
    ax.set(xlabel='SVD direction rank (zero-based, descending singular value)',ylabel='Fixed leading-rank token clusters',title='Signed cluster coordinates across the full singular spectrum')
    ax.axvspan(d*.25,d*.75,color='green',alpha=.08)
    fig.colorbar(im,ax=ax,label='Signed coordinate / largest absolute coordinate in each direction',use_gridspec=False)
    add_reading_guide(fig,['X ranks all singular directions; Y lists fixed clusters selected from leading-rank top tokens, with representative words.',
        'Red/blue show positive/negative normalized coordinates. This differs from the magnitude-only continuity plot.',
        'SVD signs are arbitrary; this experiment fixes each sign using its greatest-absolute lexical alignment. Signed continuity depends on that convention.',
        'The shaded region is the middle 25–75% of ranks. Exact coefficients and signed/permutation statistics are retained in NPZ/continuity.json.'])
    fig.savefig(path/'key_clusters_signed_coordinates.png',dpi=160); plt.close(fig)

@torch.inference_mode()
def run(args):
    name=args.model; out=OUT/('smoke' if args.smoke else name); out.mkdir(parents=True,exist_ok=True)
    meta=read(ROOT/'preliminary/results/20261207_151925_reasoning_deu_graph_adaptive'/name/'metadata.json'); cache=ROOT.parent/'cache'
    tok=AutoTokenizer.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=cache,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=cache,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval(); model.requires_grad_(False)
    words=lexical_tokens(tok)
    if args.smoke: words=words[:512]
    k=model.config.hidden_size if not args.smoke else 32
    if len(words)<k: raise RuntimeError(f'Only {len(words)} lexical words for {k} clusters')
    # Smoke tests use an actual 32-coordinate restriction to exercise the same square-basis code cheaply.
    ids=torch.tensor([w['id'] for w in words],device=model.device)
    embeddings=model.get_input_embeddings().weight[ids].float()
    if args.smoke: embeddings=embeddings[:,:k]
    mean=embeddings.mean(0); x=torch.nn.functional.normalize(embeddings-mean,dim=1)
    save(out/'lexical_tokens.json',dict(policy='English WordNet noun/verb/adjective/adverb lemmas, ASCII letters, length 3–24, sklearn stopwords removed; one canonical token per NFKC+casefold word; prefer a leading-space variant.',wordnet_sha256=hashlib.sha256(WORDNET.read_bytes()).hexdigest(),tokens=words))
    factors=[]; cluster_lists=[]; all_labels=[]; counts=[]
    save(out/'status.json',dict(state='clustering',clusters=k,lexical_words=len(words)))
    for seed in (17,37):
        saved_basis=npz_path(out/f'basis_seed{seed}.npz')
        if saved_basis.exists() and (out/f'basis_seed{seed}.json').exists() and (out/f'clusters_seed{seed}.json').exists():
            with np.load(saved_basis) as a:
                centers=torch.tensor(a['centers'],device=x.device)
                labels=torch.tensor(a['labels'],device=x.device,dtype=torch.long)
                assert centers.shape==(k,k) and len(labels)==len(words)
                assert np.allclose(a['embedding_mean'],mean.cpu().numpy(),rtol=1e-5,atol=1e-6)
                factor=dict(b=centers.T.double(),inverse=torch.tensor(a['inverse'],device=x.device),stable=torch.tensor(a['stable_inverse'],device=x.device),orthogonal=torch.tensor(a['orthogonal_basis'],device=x.device),s=torch.tensor(a['basis_singular_values'],device=x.device),metadata=read(out/f'basis_seed{seed}.json'))
            factors.append(factor); cluster_lists.append(read(out/f'clusters_seed{seed}.json')); all_labels.append(labels); counts.append(np.bincount(labels.cpu().numpy(),minlength=k))
            print('Reusing exact cluster basis',seed,flush=True)
            continue
        centers,labels,count,history=spherical_kmeans(x,k,seed,out,8 if args.smoke else args.iterations)
        records=cluster_records(x,centers,labels,words); factor=basis_factors(centers); factors.append(factor); cluster_lists.append(records); all_labels.append(labels); counts.append(count.cpu().numpy())
        save(out/f'clusters_seed{seed}.json',records)
        save(out/f'basis_seed{seed}.json',dict(**factor['metadata'],seed=seed,clusters=k,lexical_words=len(words),singletons=int((count==1).sum()),clusters_large_enough_for_80pct_of_top20=int((count>=16).sum()),max_cluster_size=int(count.max()),history=history))
        np.savez_compressed(npz_path(out/f'basis_seed{seed}.npz'),centers=centers.cpu().numpy(),labels=labels.cpu().numpy(),embedding_mean=mean.cpu().numpy(),normalized_embeddings=x.cpu().numpy(),basis_singular_values=factor['s'].cpu().numpy(),inverse=factor['inverse'].cpu().numpy(),stable_inverse=factor['stable'].cpu().numpy(),orthogonal_basis=factor['orthogonal'].cpu().numpy())
    token_coordinates=factors[0]['inverse']@x.T.double()
    token_stable=factors[0]['stable']@x.T.double()
    np.savez_compressed(npz_path(out/'lexical_token_coordinates.npz'),raw_coefficients=token_coordinates.cpu().numpy(),stable_coefficients=token_stable.float().cpu().numpy())
    del token_coordinates,token_stable
    # Same inverse applied to isotropic random directions: a concentration-artifact diagnostic.
    generator=torch.Generator(device=model.device).manual_seed(991)
    gaussian=torch.nn.functional.normalize(torch.randn(k,512,generator=generator,device=model.device),dim=0)
    null_raw=(factors[0]['inverse']@gaussian.double()).cpu().numpy(); null_stable=(factors[0]['stable']@gaussian.double()).cpu().numpy()
    save(out/'random_direction_null.json',{label:{key:float(np.mean(value)) for key,value in concentration(v).items() if key!='top_cluster'} for label,v in [('raw',null_raw),('stable',null_stable)]})
    save(out/'metadata.json',dict(model='Qwen/'+name,revision=meta['revision'],hidden_size=model.config.hidden_size,clusters=k,smoke=args.smoke,lexical_words=len(words),basis='Centered/L2-normalized input-embedding spherical-kmeans centroids, normalized to unit length',seeds=[17,37],scope='All layers: Up right singular vectors and Down left singular vectors; rank is descending singular value, not input contribution',raw_rcond=1e-10,stable_rcond=1e-4,meaning_scope='Lexical English content words with WordNet senses, not physical-concreteness ratings, multilingual completeness or monosemantic guarantees'))
    judgments={}
    jp=ROOT/'reference/NaNA_reproduce/results/interpretable_directions'/name/'judgments.jsonl'
    if jp.exists():
        grouped=defaultdict(dict)
        for line in jp.read_text().splitlines():
            r=json.loads(line); grouped[(r['layer'],r['component'])][r['polarity']]=r.get('score')
        judgments={key:('High' if 'High' in value.values() else 'NotHigh') for key,value in grouped.items() if len(value)==2}
    summaries=[]
    for layer,block in enumerate(model.model.layers):
        if args.smoke and layer: break
        for site in ('up_proj','down_proj'):
            path=out/f'layer_{layer:02d}_{site}'; path.mkdir(exist_ok=True)
            if (path/'summary.json').exists() and npz_path(path/'coordinates.npz').exists():
                summaries.append(read(path/'summary.json')); continue
            if args.smoke:
                weight=getattr(block.mlp,site).weight
                reduced=weight[:128,:k] if site=='up_proj' else weight[:k,:128]
                q,s,error=native_directions(reduced)
            else: q,s,error=native_directions(getattr(block.mlp,site).weight)
            d=len(s); topids=[]; topscores=[]; signs=[]
            for chunk in q.split(128,dim=1):
                score=x@chunk; anchor=score.abs().argmax(0); sign=torch.sign(score[anchor,torch.arange(len(anchor),device=q.device)]); sign[sign==0]=1
                score*=sign; signs.append(sign)
                pv,pi=score.topk(20,dim=0); nv,ni=(-score).topk(20,dim=0)
                topids.append(torch.stack([pi.T,ni.T],0).cpu().numpy()); topscores.append(torch.stack([pv.T,nv.T],0).cpu().numpy())
            sign=torch.cat(signs); q=q*sign; topids=np.concatenate(topids,axis=1); topscores=np.concatenate(topscores,axis=1)
            raw=(factors[0]['inverse']@q.double()).cpu().numpy(); stable=(factors[0]['stable']@q.double()).cpu().numpy()
            projection=(factors[0]['b'].T@q.double()).cpu().numpy(); other=(factors[1]['inverse']@q.double()).cpu().numpy(); orth=(factors[0]['orthogonal'].T@q).cpu().numpy()
            reconstruction=float((factors[0]['b']@torch.tensor(raw,device=q.device)-q.double()).norm()/q.double().norm())
            stable_reconstruction=float((factors[0]['b']@torch.tensor(stable,device=q.device)-q.double()).norm()/q.double().norm())
            cs={key:concentration(v) for key,v in [('raw',raw),('stable',stable),('projection',projection),('seed37',other),('orthogonal_control',orth)]}
            labels=all_labels[0].cpu().numpy(); top_labels=labels[topids]
            purity=np.array([[np.bincount(top_labels[si,r],minlength=k).max()/20 for r in range(d)] for si in range(2)])
            lead=max(2,d//10); frequency=np.bincount(top_labels[:,:lead].reshape(-1),minlength=k)
            keys=np.argsort(-frequency,kind='stable')[:min(12,k)].tolist()
            continuities={key:continuity(v) for key,v in [('raw',raw),('stable',stable),('projection',projection),('orthogonal_control',orth)]}
            for key,v in [('raw',raw),('stable',stable),('projection',projection)]: continuities[key]['key_clusters']=key_cluster_test(v,keys,counts[0])
            save(path/'continuity.json',dict(key_clusters=keys,metrics=continuities))
            rankrows=[]
            with (path/'directions.jsonl').open('w') as stream:
                for r in range(d):
                    topclusters=np.argsort(-abs(raw[:,r]))[:10].tolist()
                    row=dict(layer=layer,module=site,rank=r,rank_fraction=r/max(d-1,1),singular_value=float(s[r]),coordinate_dominant=bool(cs['raw']['dominant'][r]),stable_dominant=bool(cs['stable']['dominant'][r]),seed37_dominant=bool(cs['seed37']['dominant'][r]),top_l1_share=float(cs['raw']['top_l1_share'][r]),top_l2_share=float(cs['raw']['top_l2_share'][r]),top_to_second=float(cs['raw']['top_to_second'][r]),normalized_entropy=float(cs['raw']['normalized_entropy'][r]),top_cluster=int(cs['raw']['top_cluster'][r]),positive_top20_cluster_purity=float(purity[0,r]),negative_top20_cluster_purity=float(purity[1,r]),previous_nana_rating=judgments.get((layer,r),'Unrated') if site=='down_proj' else 'UnavailableForUp')
                    rankrows.append(row)
                    record=dict(**row,top_clusters=[dict(cluster=i,coefficient=float(raw[i,r]),representatives=cluster_lists[0][i]['representatives']) for i in topclusters],positive_tokens=[dict(token=words[int(i)]['word'],id=words[int(i)]['id'],cluster=int(labels[i]),alignment=float(v)) for i,v in zip(topids[0,r],topscores[0,r])],negative_tokens=[dict(token=words[int(i)]['word'],id=words[int(i)]['id'],cluster=int(labels[i]),alignment=-float(v)) for i,v in zip(topids[1,r],topscores[1,r])])
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
            with (path/'direction_metrics.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rankrows[0])); writer.writeheader(); writer.writerows(rankrows)
            rates={key:dict(dominant_count=int(v['dominant'].sum()),dominant_fraction=float(v['dominant'].mean()),median_top_l1=float(np.median(v['top_l1_share'])),median_top_l2=float(np.median(v['top_l2_share'])),median_entropy=float(np.median(v['normalized_entropy']))) for key,v in cs.items()}
            summary=dict(layer=layer,module=site,directions=d,svd_reconstruction_error=error,raw_basis_reconstruction_error=reconstruction,stable_basis_reconstruction_error=stable_reconstruction,rates=rates,token_purity80_count=int((purity.max(0)>=.8).sum()),seed_dominance_agreement=float((cs['raw']['dominant']==cs['seed37']['dominant']).mean()),near_degenerate_gap_fraction=float(((s[:-1]-s[1:])/s[:-1].clamp_min(1e-20)<1e-4).float().mean()),continuity={key:{kk:vv for kk,vv in value.items() if kk not in ('global_null','within_band_null','signed_global_null','signed_within_band_null','key_clusters')} for key,value in continuities.items()},key_cluster_mass={key:continuities[key]['key_clusters'] for key in ('raw','stable','projection')})
            summary['rank_bands']=[]
            for band in range(20):
                indices=np.arange(d)[np.minimum(19,np.arange(d)*20//d)==band]
                if not len(indices): continue
                summary['rank_bands'].append(dict(band=band,count=len(indices),raw_dominant=int(cs['raw']['dominant'][indices].sum()),stable_dominant=int(cs['stable']['dominant'][indices].sum()),median_top_l1=float(np.median(cs['raw']['top_l1_share'][indices])),median_top_l2=float(np.median(cs['raw']['top_l2_share'][indices]))))
            summary['rating_association']={}
            for label in ('High','NotHigh','Unrated','UnavailableForUp'):
                selected=[r for r in rankrows if r['previous_nana_rating']==label]
                summary['rating_association'][label]=dict(count=len(selected),dominant=sum(r['coordinate_dominant'] for r in selected),stable_dominant=sum(r['stable_dominant'] for r in selected))
            summary['l1_sensitivity']={str(threshold):int(((cs['raw']['top_l1_share']>=threshold)&(cs['raw']['top_to_second']>=2)).sum()) for threshold in (.3,.5,.7)}
            np.savez_compressed(npz_path(path/'coordinates.npz'),directions=q.cpu().numpy(),singular_values=s.cpu().numpy(),canonical_signs=sign.cpu().numpy(),raw_coefficients=raw,stable_coefficients=stable.astype(np.float32),centroid_projections=projection.astype(np.float32),seed37_coefficients=other,orthogonal_control=orth,top_token_indices=topids,top_token_scores=topscores)
            figures(out,site,layer,s.cpu().numpy(),raw,stable,topids,topscores,words,cluster_lists[0],keys,summary)
            save(path/'summary.json',summary); summaries.append(summary); save(out/'summary.json',summaries)
            save(out/'status.json',dict(state='analyzing',completed=len(summaries),total=2*len(model.model.layers),layer=layer,module=site))
            print(name,layer,site,'complete; raw dominant',rates['raw']['dominant_count'],'stable',rates['stable']['dominant_count'],flush=True)
            report(); del q,s,raw,stable,projection,other,orth,cs; gc.collect(); torch.cuda.empty_cache()
    save(out/'status.json',dict(state='complete',modules=len(summaries))); report()


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=['# Token-cluster reference coordinates for native DEU directions','','## Questions and scope','','1. How many Up detector / Down effector directions are dominated by one lexical cluster? 2. Do middle-singular-rank directions reuse or vary smoothly along lexical clusters prominent among leading-rank directions? This is a static weight-space experiment. It does not use inputs, infer task importance from singular rank, or equate coordinate concentration with validated interpretability.','','## Reproducible method','','- English WordNet noun/verb/adjective/adverb lemmas with 3–24 ASCII letters; remove sklearn English stopwords. Match standalone decoded vocabulary strings after Unicode NFKC, whitespace stripping and casefolding. Deduplicate lexical forms, preferring a leading-space token then lowercase. Tokenization still permits context-dependent subword uses. This is a reproducible lexical-meaning proxy, not a guarantee of physical concreteness, a single sense, or multilingual completeness.','- Center the selected INPUT embedding vectors by their lexical mean, then L2-normalize each vector. Spherical k-means uses exactly hidden_size clusters, with seeds 17 and 37; preserve nonempty clusters by documented least-fit-token transfers. Every centroid is normalized. All cluster members and representative words are retained. No original model or SAE is trained; clustering is data-dependent optimization.','- Each cluster contributes one centroid column to B. B is square but generally oblique. Vector-expansion coordinates are C=B^+D, not B^T D. For Up detectors the functional weights after changing hidden coordinates h=Bc are B^T v; these are different from expanding v itself in B. Token dot products obey c_token^T (B^T B) c_direction, so cosine between raw coefficient vectors is only a coordinate-profile diagnostic, not physical semantic cosine. Full lexical token coordinates are retained separately. Raw float64 pseudoinverse uses rcond=1e-10; stable control truncates at 1e-4. Also retain centroid projections, nearest orthogonal-basis coordinates and the second clustering seed. Basis condition number, numerical ranks and reconstruction errors are mandatory diagnostics. Orthogonalized control axes are mixtures of clusters, not pure token axes.','- Decompose EVERY layer\'s up_proj and down_proj with FP32 reduced SVD, verify reconstruction. Up uses right singular vectors, Down uses left singular vectors: both are in hidden space. Intermediate-space singular vectors are outside this embedding dictionary. Rank is zero-based descending singular value. Canonical sign makes the largest-absolute lexical alignment positive. Sign-invariant magnitude continuity is primary.','- Primary absolute coordinate dominance requires top |C| / sum |C| >=0.50 AND top/second >=2. Report coefficient-square shares, entropy, stable-inverse / seed controls and positive/negative top-20 token cluster purity separately. Coefficient-square share is NOT explained physical vector energy for an oblique basis. Also compare isotropic random directions transformed by the same inverse, because ill-conditioning can create artificial dominance.','- Key clusters are selected only from the leading 10% of SVD directions\' top-20 lexical token lists (both signs). Middle ranks are 25–75%. Measure both canonical-sign and magnitude-profile adjacent cosine, dominant-cluster persistence, and nearest leading-rank profile similarity. Compare order continuity against 100 global and within-decile rank permutations. Compare middle-rank key-cluster mass with 200 size-matched random key sets. Module-summary continuity p-values receive Benjamini–Hochberg correction across layers and Up/Down within each model/coordinate family; partial-run q-values are provisional. A smoothed plot alone is not evidence; sign and nearly degenerate singular subspaces can alter individual directions.','- Original NaNA-style signed token-rank heatmaps retain token text in every cell. Cluster-coordinate heatmaps put representative words/cluster IDs in every cell. Every figure includes an English reading guide. Filtered normalized-embedding readouts differ from original unfiltered/raw vocabulary projections. For Qwen3 the LM head is untied; the primary Down coordinate system here follows the user\'s INPUT-embedding dictionary, and is not claimed to be the same as an LM-head readout.','- Existing fully rated Down direction records may be joined by layer/rank (High if either sign is High); no new API judging is performed. Missing labels and Up labels remain unknown. A non-dominant direction is called mixed-coordinate, not automatically non-interpretable.','- Raw directions, all coordinates, centroids, inverse matrices and labels are stored under central ignored npz_artifacts. All CSV/JSON/figures remain visible. Qwen3-14B fills the project\'s existing requested 13B slot.','','## Input-specific TF-IDF follow-up','', '[Fixed-input cluster selection and single-cluster curves](input_tfidf/report.md). New input_tfidf_cluster_curve.png files are saved beside each original key_clusters_rank_continuity.png. Selection uses text/background frequencies, not SVD curve shape.','', '## Results','']
    for name in MODELS:
        out=OUT/name; state=read(out/'status.json') if (out/'status.json').exists() else {'state':'queued'}
        lines += [f'### {name}','',f'Status: `{state}`','']
        if not (out/'summary.json').exists(): continue
        rows=read(out/'summary.json'); meta=read(out/'metadata.json')
        basis=read(out/'basis_seed17.json')
        lines += [f"Lexical tokens: {meta['lexical_words']}; clusters: {meta['clusters']}; basis condition: {basis['condition_number']:.3g}; raw / stable numerical ranks: {basis['rank_at_1e_10']} / {basis['rank_at_1e_4']}. Singleton clusters: {basis['singletons']}. Clusters with >=16 members (required for 80% of a 20-token list): {basis.get('clusters_large_enough_for_80pct_of_top20','unknown')}.",'',
                  '| Module | Analyzed directions | Raw dominant | Stable dominant | Projection dominant | Top-token purity >=80% |','|---|---:|---:|---:|---:|---:|']
        for site in ('up_proj','down_proj'):
            rr=[r for r in rows if r['module']==site]; total=sum(r['directions'] for r in rr)
            lines.append(f"| {site} | {total} | {sum(r['rates']['raw']['dominant_count'] for r in rr)} | {sum(r['rates']['stable']['dominant_count'] for r in rr)} | {sum(r['rates']['projection']['dominant_count'] for r in rr)} | {sum(r['token_purity80_count'] for r in rr)} |")
        rating={label:dict(count=sum(r.get('rating_association',{}).get(label,{}).get('count',0) for r in rows),dominant=sum(r.get('rating_association',{}).get(label,{}).get('dominant',0) for r in rows)) for label in ('High','NotHigh','Unrated','UnavailableForUp')}
        lines += ['','Existing native-direction rating coverage (only fully judged Down components are classified): `'+str(rating)+'`. NotHigh includes Medium/Low/null and is not a proof of absent information. Filtered-cluster readout differs from the original rating vocabulary.','']
        null=read(out/'random_direction_null.json')
        lines += [f"Isotropic-direction null dominant fraction: raw={null['raw']['dominant']:.4f}, stable={null['stable']['dominant']:.4f}. Compare against this before interpreting coordinate concentration.", '', f'[Random-direction controls]({name}/random_direction_null.json)', '']
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        for site,marker in [('up_proj','o'),('down_proj','s')]:
            rr=[r for r in rows if r['module']==site]
            for key,style in [('raw','-'),('stable','--'),('seed37',':')]:
                axes[0].plot([r['layer'] for r in rr],[r['rates'][key]['dominant_fraction'] for r in rr],linestyle=style,marker=marker,markersize=3,label=site+'/'+key)
            axes[1].plot([r['layer'] for r in rr],[r['continuity']['raw']['adjacent_magnitude_cosine']-r['continuity']['raw']['within_band_null_mean'] for r in rr],marker=marker,label=site+'/raw')
            axes[1].plot([r['layer'] for r in rr],[r['continuity']['stable']['adjacent_magnitude_cosine']-r['continuity']['stable']['within_band_null_mean'] for r in rr],marker=marker,ls='--',label=site+'/stable')
        axes[0].set(xlabel='Layer ID (zero-based)',ylabel='Fraction of directions with one dominant cluster',ylim=(0,1),title='Coordinate concentration with numerical/seed controls'); axes[0].legend(fontsize=7)
        axes[1].axhline(0,color='gray',ls=':'); axes[1].set(xlabel='Layer ID',ylabel='Adjacent cosine minus within-rank-band shuffled mean',title='Does singular-rank order carry extra continuity?'); axes[1].legend(fontsize=7)
        add_reading_guide(fig,['Left X: layer; Y: fraction satisfying top absolute coefficient share >=0.50 and top/second >=2.',
            'raw uses the original centroid inverse; stable truncates small singular values; seed37 repeats clustering with another seed.',
            'up_proj denotes input-space detector directions; down_proj denotes output-space effector directions, both read through the input-embedding dictionary.',
            'Right Y: observed neighboring-rank magnitude similarity minus the shuffled-order mean within 10 rank bands; positive values indicate excess continuity.',
            'These are static coordinates, not input activations, task salience or a semantic interpretability certificate. Basis conditioning can change the result.'])
        fig.savefig(out/'dominance_and_continuity.png',dpi=160); plt.close(fig)
        rankbands=[]
        fig,rankaxes=plt.subplots(1,2,figsize=(14,5))
        for ax,site in zip(rankaxes,('up_proj','down_proj')):
            selected=[r for r in rows if r['module']==site]
            for band in range(20):
                entries=[b for r in selected for b in r.get('rank_bands',[]) if b['band']==band]
                if not entries: continue
                rankbands.append(dict(module=site,band=band,rank_fraction=(band+.5)/20,count=sum(e['count'] for e in entries),raw_fraction=sum(e['raw_dominant'] for e in entries)/sum(e['count'] for e in entries),stable_fraction=sum(e['stable_dominant'] for e in entries)/sum(e['count'] for e in entries),median_top_l1=float(np.median([e['median_top_l1'] for e in entries]))))
            rr=[r for r in rankbands if r['module']==site]
            for metric,label in [('raw_fraction','Raw dominance fraction'),('stable_fraction','Stable dominance fraction'),('median_top_l1','Median top-cluster absolute share')]:
                ax.plot([r['rank_fraction'] for r in rr],[r[metric] for r in rr],marker='.',label=label)
            ax.axvspan(.25,.75,color='gray',alpha=.1,label='Middle 25–75%'); ax.set(xlabel='Relative SVD rank (0 = largest singular value)',ylabel='Fraction / absolute-coordinate share',ylim=(0,1),title=site); ax.legend(fontsize=7)
        add_reading_guide(fig,['X is the normalized descending-singular-value rank, aggregated into 20 bins across analyzed layers; Y is a fraction or share.',
            'Raw and stable fractions count directions with top L1 share >=0.50 and top/second >=2; stable truncates the centroid inverse.',
            'Median top-cluster share is the median of layer-bin medians; the shaded region identifies middle ranks, not middle layers.',
            'Interpretability is not assigned from these curves. Small clusters, oblique-basis conditioning and seed sensitivity must be checked.'])
        fig.savefig(out/'dominance_by_svd_rank.png',dpi=160); plt.close(fig)
        if rankbands:
            with (out/'rank_band_summary.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rankbands[0])); writer.writeheader(); writer.writerows(rankbands)
        flat=[]
        for r in rows:
            for key in ('raw','stable','projection'):
                c=r['continuity'][key]; flat.append(dict(layer=r['layer'],module=r['module'],coordinate_type=key,**r['rates'][key],adjacent_cosine=c['adjacent_magnitude_cosine'],within_band_null=c['within_band_null_mean'],p=c['within_band_p'],reconstruction=r['raw_basis_reconstruction_error'] if key=='raw' else (r['stable_basis_reconstruction_error'] if key=='stable' else None)))
        for coordinate_type in ('raw','stable','projection'):
            selected=[r for r in flat if r['coordinate_type']==coordinate_type]
            pvalues=np.array([r['p'] for r in selected]); order=np.argsort(pvalues); qvalues=np.minimum.accumulate((pvalues[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1].clip(0,1)
            for index,qvalue in zip(order,qvalues): selected[int(index)]['within_model_coordinate_family_BH_q']=float(qvalue)
        with (out/'module_summary.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in flat for key in row))); writer.writeheader(); writer.writerows(flat)
        lines += ['',f'![Dominance and continuity]({name}/dominance_and_continuity.png)', '', f'![Dominance by singular rank]({name}/dominance_by_svd_rank.png)','',f'[Module metrics]({name}/module_summary.csv) · [Cluster members]({name}/clusters_seed17.json)','',
                  '| Layer / module | Token rank heatmaps | Cluster coordinate heatmap | Key-cluster continuity |','|---|---|---|---|']
        for r in rows:
            prefix=f"{name}/layer_{r['layer']:02d}_{r['module']}"
            lines.append(f"| {r['layer']} / {r['module']} | [positive]({prefix}/tokens_positive.png), [negative]({prefix}/tokens_negative.png) | [tokens + coefficients]({prefix}/cluster_coordinates_tokens.png) | [magnitude]({prefix}/key_clusters_rank_continuity.png), [signed]({prefix}/key_clusters_signed_coordinates.png) |")
        lines += ['']
    lines += ['## Conclusion policy','','Continuity claims require excess over shuffled-order controls and agreement with stable/projection controls. Raw-coordinate dominance that disappears after truncation or resembles isotropic random directions may be a basis-conditioning artifact. Clusters and directions do not correspond one-to-one to concepts; rank-midpoint effects are not evidence of task importance or safe pruning.']
    (OUT/'report.md').write_text('\n'.join(lines))


def self_test():
    b=np.array([[1.,.9],[0.,.2]]); directions=np.eye(2)
    c=np.linalg.solve(b,directions); assert np.linalg.norm(b@c-directions)<1e-12
    assert np.linalg.norm(b.T@directions-c)>1
    v=np.array([[4.,.1],[.1,4.],[.1,.1]])
    assert concentration(v)['dominant'].all()
    x=np.exp(-((np.arange(64)[:,None]-np.linspace(0,63,128)[None,:])/4)**2)
    ctest=continuity(x)
    assert ctest['adjacent_magnitude_cosine']>ctest['within_band_null_mean']+.001
    assert np.array_equal(concentration(v)['dominant'],concentration(-v)['dominant'])
    print('Oblique-coordinate versus projection, reconstruction and dominance / sign invariance / smooth-rank permutation controls passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--model',choices=MODELS); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--report',action='store_true'); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--iterations',type=int,default=40); args=parser.parse_args()
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    if args.self_test: self_test()
    elif args.report: report()
    else: run(args)
