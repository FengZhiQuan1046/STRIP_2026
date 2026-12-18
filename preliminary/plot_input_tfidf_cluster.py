#!/usr/bin/env python3
"""Select one input-specific lexical cluster without looking at SVD curves."""
import argparse,csv,json,re,sys,unicodedata,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from deu_circuits import MODELS,TASKS,save
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=ROOT/'preliminary/results/20261208_225657_token_cluster_basis_v1'
OUT=BASE/'input_tfidf'
CASES=ROOT/'preliminary/results/20261208_001139_deu_dependency_mechanisms_v1'
IMAGE='input_tfidf_cluster_curve.png'

def read(p): return json.loads(p.read_text())
def normalize(word): return unicodedata.normalize('NFKC',word).casefold()

class LexicalMatcher:
    def __init__(self,words):
        self.words=set(words); self.cache={}; self.exceptions=defaultdict(dict)
        archive=ROOT.parent/'cache/token_cluster_basis/wordnet.zip'
        self.rules={'noun':[('s',''),('ses','s'),('ves','f'),('xes','x'),('zes','z'),('ches','ch'),('shes','sh'),('men','man'),('ies','y')],
                    'verb':[('s',''),('ies','y'),('es','e'),('es',''),('ed','e'),('ed',''),('ing','e'),('ing','')],
                    'adj':[('er',''),('est',''),('er','e'),('est','e')]}
        if archive.exists():
            with zipfile.ZipFile(archive) as z:
                for pos in ('noun','verb','adj','adv'):
                    for line in z.read('wordnet/'+pos+'.exc').decode().splitlines():
                        entries=line.split()
                        if entries: self.exceptions[pos][entries[0]]=entries[1:]
    def lemma(self,word):
        if word in ENGLISH_STOP_WORDS or word in {'does','did','doing','was','were','is','are','am','has','have','had','having','being'}: return None
        if word in self.cache: return self.cache[word]
        candidates=[word]
        for pos in ('noun','verb','adj','adv'):
            candidates.extend(self.exceptions[pos].get(word,[]))
            for ending,replacement in self.rules.get(pos,[]):
                if word.endswith(ending): candidates.append(word[:-len(ending)]+replacement)
        answer=next((w for w in candidates if w in self.words),None)
        self.cache[word]=answer; return answer
    def count(self,text,word_cluster,k):
        counts=np.zeros(k,np.int32); matched=defaultdict(Counter); misses=0
        for raw in re.findall(r'[A-Za-z]+',unicodedata.normalize('NFKC',text)):
            form=raw.casefold(); word=self.lemma(form)
            if word is None: misses+=1; continue
            cluster=word_cluster[word]; counts[cluster]+=1; matched[cluster][word]+=1
        return counts,matched,misses

def score_clusters(query,background,background_tasks,task):
    n=len(background); df=(background>0).sum(0)
    idf=np.log((n+1)/(df+1))+1
    others=[t for t in TASKS if t!=task]; task_df=np.zeros(len(query),np.int32)
    for other in others:
        ids=np.array([t==other for t in background_tasks]); task_df+=(background[ids]>0).any(0)
    other_task_idf=np.log((len(others)+1)/(task_df+1))+1
    tf=query/max(int(query.sum()),1)
    score=tf*idf*other_task_idf
    return dict(tf=tf,document_frequency=df,document_idf=idf,other_task_frequency=task_df,other_task_idf=other_task_idf,score=score)

def fixed_case(task):
    cases={name:read(CASES/name/'cases.json') for name in MODELS}
    sets=[{c['id'] for c in cases[name] if c['task']==task and c['split']=='test'} for name in MODELS]
    shared=set.intersection(*sets)
    chosen=next(c for c in cases[MODELS[0]] if c['task']==task and c['split']=='test' and c['id'] in shared)
    result={name:next(c for c in cases[name] if c['id']==chosen['id'] and c['task']==task) for name in MODELS}
    assert len({c['prompt'] for c in result.values()})==1
    return cases,result

def smooth(y,width):
    return np.arange(len(y)-width+1)+(width-1)/2,np.convolve(y,np.ones(width)/width,mode='valid')

@torch.inference_mode()
def extract_curve(path,cluster,device):
    curves={}
    with np.load(npz_path(path/'coordinates.npz')) as z:
        for field,short in [('raw_coefficients','raw'),('stable_coefficients','stable')]:
            values=torch.as_tensor(z[field],device=device)
            signed=values[cluster].clone(); denominator=values.abs().sum(0).clamp_min(1e-30)
            curves[short+'_coefficient']=signed.cpu().numpy()
            curves[short+'_share']=(signed.abs()/denominator).cpu().numpy()
            del values,denominator,signed
        curves['centroid_alignment']=z['centroid_projections'][cluster].copy()
        curves['singular_values']=z['singular_values'].copy()
    return curves

def figure(path,curves,selection,layer,site):
    rank=np.arange(len(curves['raw_coefficient'])); width=max(3,len(rank)//50)
    fig,axes=plt.subplots(3,1,figsize=(14,10))
    colors={'raw':'tab:blue','stable':'tab:orange'}
    for prefix,label in [('raw','Raw centroid inverse'),('stable','Truncated inverse (rcond=1e-4)')]:
        for panel,suffix in [(0,'coefficient'),(1,'share')]:
            y=curves[prefix+'_'+suffix]
            axes[panel].plot(rank,y,color=colors[prefix],lw=.5,alpha=.25)
            xx,yy=smooth(y,width); axes[panel].plot(xx,yy,color=colors[prefix],lw=1.4,label=label+f' | mean over {width} ranks')
    y=curves['centroid_alignment']; axes[2].plot(rank,y,color='tab:green',lw=.5,alpha=.25)
    xx,yy=smooth(y,width); axes[2].plot(xx,yy,color='tab:green',label=f'Centroid cosine alignment | mean over {width} ranks')
    axes[0].axhline(0,color='gray',lw=.6); axes[2].axhline(0,color='gray',lw=.6)
    axes[0].set_ylabel('Signed cluster expansion coefficient')
    axes[1].set_ylabel('Absolute coefficient / sum over clusters'); axes[1].set_ylim(bottom=0)
    axes[2].set_ylabel('Cosine alignment with cluster centroid')
    for ax in axes:
        ax.set_xlim(0,len(rank)-1); ax.set_xlabel('SVD direction rank (zero-based, descending singular value)')
        ax.axvspan(.25*len(rank),.75*len(rank),color='gray',alpha=.08)
        ax.legend(fontsize=8,loc='upper right')
    titlewords=', '.join(selection['matched_input_words'])[:85]
    fig.suptitle(f"{selection['model']} | layer {layer} | {site} | input-TF-IDF cluster C{selection['cluster']}\n"
                 f"Task: {selection['task']} | matched input words: {titlewords}",fontsize=12)
    add_reading_guide(fig,[
        f"Input ID: {selection['case_id'][:20]}...; full actual tokenized input is in input_tfidf_cluster_curve.json.",
        'The cluster is chosen from this input and balanced background text only; no coefficient curve or output label is used to select it.',
        'Score = input cluster term frequency x document IDF x other-task IDF; the same selected cluster is plotted in all layers of this model.',
        'Top Y: signed expansion coefficient in the nonorthogonal centroid basis. Blue is the raw inverse; orange truncates small singular values.',
        'Middle Y: absolute coefficient share among all clusters. This coordinate share is not explained physical energy.',
        'Bottom Y: cosine alignment to the unit cluster centroid; this is a projection, not an expansion coefficient.',
        'Thin faint lines are unsmoothed; thick lines are moving means. Gray shading marks the middle 25–75% of SVD ranks.',
        'Input determines WHICH cluster is selected; these are static SVD profiles, not input activations or causal-necessity evidence.'
    ])
    fig.savefig(path/IMAGE,dpi=160); plt.close(fig)


def run(name,allcases,query,device,limit=None):
    modelroot=BASE/name; out=OUT/name; out.mkdir(parents=True,exist_ok=True)
    lexical=read(modelroot/'lexical_tokens.json')['tokens']; clusters=read(modelroot/'clusters_seed17.json'); k=len(clusters)
    words={item['word']:c['cluster'] for c in clusters for item in c['members']}
    matcher=LexicalMatcher(words)
    meta=read(modelroot/'metadata.json')
    tok=AutoTokenizer.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True)
    # Exactly the prompt tokens fed to the previous reasoning experiment; no ground-truth response.
    inputtext=tok.decode(query['input_ids'],skip_special_tokens=True)
    querycounts,matched,missed=matcher.count(inputtext,words,k)
    if not querycounts.sum(): raise RuntimeError('No input words map to this lexical dictionary')
    background=[]; background_ids=[]; background_tasks=[]; background_texts=[]
    for task in TASKS:
        selected=[c for c in allcases if c['task']==task and c['split']=='train'][:16]
        if len(selected)!=16: raise RuntimeError(f'{task}: background must contain 16 training prompts')
        for c in selected:
            if c['id']==query['id'] and c['task']==query['task']: raise RuntimeError('Query leaked into IDF corpus')
            text=tok.decode(c['input_ids'],skip_special_tokens=True)
            counts,_,_=matcher.count(text,words,k); background.append(counts)
            background_ids.append(c['id']); background_tasks.append(task); background_texts.append(text)
    background=np.array(background); scores=score_clusters(querycounts,background,background_tasks,query['task'])
    ranking=sorted(range(k),key=lambda i:(-scores['score'][i],-querycounts[i],i)); cluster=int(ranking[0])
    chosen=dict(model=name,task=query['task'],case_id=query['id'],original_prompt=query['prompt'],actual_input_text=inputtext,
        input_token_ids=query['input_ids'],cluster=cluster,cluster_size=clusters[cluster]['size'],cluster_representatives=clusters[cluster]['representatives'],
        matched_input_words=dict(matched[cluster]),matched_lexical_occurrences=int(querycounts.sum()),unmatched_word_occurrences=int(missed),
        score=float(scores['score'][cluster]),tf=float(scores['tf'][cluster]),document_idf=float(scores['document_idf'][cluster]),
        document_frequency=int(scores['document_frequency'][cluster]),other_task_idf=float(scores['other_task_idf'][cluster]),other_task_frequency=int(scores['other_task_frequency'][cluster]),
        background_documents=len(background),background_tasks=len(TASKS),background_documents_per_task=16,
        formula='TF(c,x)=count(c,x)/sum_j count(j,x); IDF_doc=1+ln((N+1)/(df_doc+1)); IDF_other_tasks=1+ln((T_other+1)/(df_other_tasks+1)); score=TF*IDF_doc*IDF_other_tasks.',
        limitations='Input-specific lexical relevance only, not causal need. Context-free WordNet morphology is a matching heuristic; no output labels or SVD curves select the cluster.')
    save(out/'selection.json',chosen)
    save(out/'background.json',dict(ids=background_ids,tasks=background_tasks,actual_inputs=background_texts))
    table=[]
    for c in ranking:
        table.append(dict(cluster=c,size=clusters[c]['size'],representatives=' | '.join(clusters[c]['representatives']),input_count=int(querycounts[c]),matched_words=' | '.join(matched[c]),
          **{key:float(value[c]) for key,value in scores.items()}))
    with (out/'cluster_tfidf_ranking.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    np.savez_compressed(npz_path(out/'tfidf_counts.npz'),input_counts=querycounts,background_counts=background,**scores)
    paths=sorted(modelroot.glob('layer_*_proj'))
    if limit: paths=paths[:limit]
    index=[]
    for i,path in enumerate(paths):
        layer=int(path.name.split('_')[1]); site='_'.join(path.name.split('_')[2:])
        curves=extract_curve(path,cluster,device)
        figure(path,curves,chosen,layer,site)
        save(path/'input_tfidf_cluster_curve.json',dict(selection=chosen,layer=layer,module=site,figure=IMAGE,
             curve_fields=list(curves),coordinate_source=str(npz_path(path/'coordinates.npz')),selection_independent_of_direction_order=True))
        with (path/'input_tfidf_cluster_curve.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['rank',*curves]); writer.writeheader()
            for rank in range(len(curves['raw_coefficient'])): writer.writerow(dict(rank=rank,**{key:float(value[rank]) for key,value in curves.items()}))
        np.savez_compressed(npz_path(out/(path.name+'_curve.npz')),**curves)
        index.append(dict(layer=layer,module=site,figure='../'+name+'/'+path.name+'/'+IMAGE))
        save(out/'index.json',index); save(out/'status.json',dict(state='plotting',completed=len(index),total=len(paths),selected_cluster=cluster))
        print(name,path.name,'input cluster',cluster,'figure',i+1,'/',len(paths),flush=True)
    save(out/'status.json',dict(state='preview_complete' if limit else 'complete',figures=len(index),selected_cluster=cluster)); report()


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    text=['# Input-specific cluster curves selected by TF-IDF-style relevance','','The cluster is selected from the actual tokenized input and background text. SVD curves are not used in selection. This is lexical specificity, not evidence that the model causally needs the selected cluster.','','## Scoring','','For each model, map input words to its existing seed-17 lexical clusters. Apply NFKC/casefold and exact dictionary matching, then deterministic WordNet exception/suffix fallback (noun, verb, adjective, adverb). The fallback is not contextual sense disambiguation. Use a common fixed ARC-Challenge test case across all three models. The IDF corpus contains 16 training inputs from each of eight reasoning datasets, with the query excluded. Count only actual prompt tokens; never use the ground-truth response.','',
          r'$$s(c,x)=\frac{n(c,x)}{\sum_j n(j,x)}\left[1+\log\frac{129}{1+df_{doc}(c)}\right]\left[1+\log\frac{8}{1+df_{other\ tasks}(c)}\right].$$','',
          'The second factor downweights clusters common across 128 documents. The third downweights clusters found in the seven datasets other than the query task. An unseen cluster gets the largest IDF; this does not establish that it is representative of the target task. Larger clusters can match more words; cluster sizes and all scores are retained. Select the highest score (ties: input count, then cluster ID). Keep this cluster fixed across all layers and both modules of that model. Cluster IDs are model-specific.','','## Figures and raw data','']
    for name in MODELS:
        out=OUT/name
        text += [f'### {name}','']
        if not (out/'selection.json').exists(): text+=['Pending.','']; continue
        s=read(out/'selection.json')
        with (out/'cluster_tfidf_ranking.csv').open() as stream: ranking=list(csv.DictReader(stream))
        tied=[r for r in ranking if np.isclose(float(r['score']),s['score'],rtol=1e-12,atol=1e-14)]
        save(out/'top_score_ties.json',dict(selected_cluster=s['cluster'],tie_break='input count descending, then cluster ID ascending',tied_clusters=[dict(cluster=int(r['cluster']),matched_words=r['matched_words'],score=float(r['score'])) for r in tied]))
        state=read(out/'status.json') if (out/'status.json').exists() else {'state':'selecting'}
        text += [f"Status: `{state}`. Selected cluster: **C{s['cluster']}**, matched input words: **{', '.join(s['matched_input_words'])}**. Representatives: {', '.join(s['cluster_representatives'][:5])}.",'',
          f"Task: `{s['task']}`. Case: `{s['case_id']}`. Score: {s['score']:.6g}; input count: {sum(s['matched_input_words'].values())}; document frequency: {s['document_frequency']}/128; other-task frequency: {s['other_task_frequency']}/7.",'',
          'Actual input:','', '```text',s['actual_input_text'],'```','',f'Top-score ties: **{len(tied)}** ({", ".join(r["matched_words"] for r in tied)}). One is shown by deterministic tie-break; it is not claimed uniquely necessary. See [ties]({name}/top_score_ties.json).', '', f'[Full selection metadata]({name}/selection.json) · [All cluster scores]({name}/cluster_tfidf_ranking.csv)','',
          '| Layer | Module | Input-specific cluster curve (same original folder) |','|---|---|---|']
        if (out/'index.json').exists():
            for row in read(out/'index.json'): text.append(f"| {row['layer']} | {row['module']} | [curve]({row['figure']}) |")
        text += ['']
    text+=['## Reading the curve','','The input changes which cluster is selected; it does not change the stored static SVD curves. The upper panel shows signed oblique-basis coefficients. The middle panel shows their absolute share among all clusters. Blue is the original inverse, orange the truncated inverse. The lower panel shows the centroid cosine projection, a different quantity. Faint traces retain every rank; thick traces are moving means and do not prove continuity. All x axes are descending-singular-value rank, not layer or token rank. Every figure includes an English reading guide.','']
    (OUT/'report.md').write_text('\n'.join(text))


def self_test():
    background=np.array([[1,0],[1,1],[1,0],[1,0],[1,0],[1,0],[1,0],[1,0]])
    q=np.array([1,1]); tasks=list(TASKS)
    s=score_clusters(q,background,tasks,'arcc')
    assert s['score'][1]>s['score'][0]
    assert np.all(s['score']>=0)
    print('TF-IDF common-versus-rare cluster control passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=list(TASKS),default='arcc'); p.add_argument('--model',choices=MODELS); p.add_argument('--limit',type=int); p.add_argument('--report',action='store_true'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.set_num_threads(8)
    if a.self_test: self_test()
    elif a.report: report()
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        cases,query=fixed_case(a.task); device=torch.device('cuda:0')
        if not torch.cuda.is_available(): raise RuntimeError('Use the GPU1 runner; CUDA unavailable')
        save(OUT/'fixed_case.json',dict(task=a.task,id=query[MODELS[0]]['id'],prompt=query[MODELS[0]]['prompt']))
        for name in ([a.model] if a.model else MODELS): run(name,cases[name],query[name],device,a.limit)
