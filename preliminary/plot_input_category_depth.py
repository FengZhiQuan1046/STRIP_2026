#!/usr/bin/env python3
"""Independent category-depth figures from cached token projection energies."""
import argparse,re,textwrap
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import input_token_direct_projection as base
SOURCE=base.ROOT/'preliminary/results/20261210_003911_input_token_peak_attribution_v1'
INPUTS=base.ROOT/'preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1'
OUT=base.ROOT/'preliminary/results/20261210_010448_input_token_category_depth_v1'
QUESTION='Which body system protects the brain from getting bumped?'
TAGS={'which':'WDT','body':'NN','system':'NN','protects':'VBZ','the':'DT','brain':'NN','from':'IN','getting':'VBG','bumped':'VBN',
      'circulatory':'JJ','nervous':'JJ','skeletal':'JJ','digestive':'JJ'}
CATALOG=[
 ('verbs','Verbs','Protects, getting and bumped, including the passive auxiliary.','question'),
 ('lexical_verbs','Lexical verbs','Protects and passive participle bumped; exclude auxiliary getting.','question'),
 ('auxiliaries','Verbal auxiliaries','Getting in the get-passive construction.','question'),
 ('subjects','Main-clause subject heads','System is the subject head of protects.','question'),
 ('subject_phrases','Complete main-clause subject phrase','Which body system; includes determiner and noun modifier.','question'),
 ('objects','Main-clause direct-object heads','Brain is the direct-object head of protects.','question'),
 ('object_phrases','Complete main-clause direct-object phrase','The brain; includes its determiner.','question'),
 ('nouns','Nouns','Body, brain and five occurrences of system. Body is a noun modifier, not an adjective.','question and choices'),
 ('adjectives','Adjectives','Circulatory, nervous, skeletal and digestive modify the choice noun system.','choices'),
 ('adverbs','Adverbs','No adverbs occur here. Energy is undefined, not zero.','question and choices'),
 ('determiners','Determiners','Which and all five occurrences of the.','question and choices'),
 ('prepositions','Prepositions','From introduces the gerund/passive complement.','question'),
 ('function_words','Function words','Determiners, from and passive auxiliary getting.','question and choices'),
 ('lexical_content','Lexical content words','Nouns, lexical verbs and adjectives; exclude auxiliary getting.','question and choices'),
 ('high_tfidf','High TF-IDF words','Original top-five word TF-IDF scores plus all cutoff ties, with unchanged score weights.','full prompt'),
 ('question_high_tfidf','High TF-IDF words in the question','Original keyword selection/weights restricted to the question and renormalized.','question'),
 ('other_words','Other linguistic words','Word occurrences outside the original high-TF-IDF set.','question and choices'),
 ('question_words','Question words','All nine question word occurrences; exclude punctuation.','question'),
 ('choice_words','Answer-choice words','All choice words; exclude A/B/C/D labels, colons and line breaks.','choices'),
 ('formatting_tokens','Prompt-format tokens','BPE positions outside linguistic word spans, including labels, Answer:, punctuation and line breaks.','full prompt'),
 ('punctuation_tokens','Punctuation and line-break tokens','Punctuation/whitespace-only BPE tokens, including the combined question-mark/newline.','full prompt'),
 ('choice_labels','Answer-choice label tokens','Exact A, B, C and D label positions.','full prompt'),
 ('all_input','All input token positions','Original uniform position average, including repeated tokens.','full prompt'),
 ('unique_input','Unique input token IDs','Each distinct non-special input ID receives equal total weight.','full prompt')]


def annotate(doc):
    assert doc['text'].splitlines()[0]==QUESTION
    words=[]; labels=[]; cursor=0
    for i,line in enumerate(doc['text'].splitlines(keepends=True)):
        if i==0: start=0; scope='question'
        elif re.match(r'^[A-D]:',line): start=line.index(':')+1; scope='choice'; labels.append((cursor,cursor+1))
        else:
            assert line.strip()=='Answer:'
            cursor+=len(line); continue
        for match in re.finditer(r'[A-Za-z]+',line[start:]):
            word=match.group(); low=word.casefold(); assert low in TAGS
            a=cursor+start+match.start(); b=cursor+start+match.end()
            overlap=np.array([max(0,min(b,v)-max(a,u)) for u,v in doc['offsets']],float)
            assert overlap.sum()==len(word)
            w=overlap/overlap.sum(); role=None
            if scope=='question' and low in ['which','body','system']: role='main_subject_phrase'
            if scope=='question' and (low=='brain' or low=='the'): role='main_direct_object_phrase'
            words.append(dict(word=word,lower=low,tag=TAGS[low],scope=scope,character_span=[a,b],role=role,
                token_positions=np.flatnonzero(w).tolist(),piece_weights=w[w>0].tolist(),position_weights=w.tolist()))
        cursor+=len(line)
    assert len(words)==21
    assert [w['word'] for w in words if w['role']=='main_subject_phrase']==['Which','body','system']
    assert [w['word'] for w in words if w['role']=='main_direct_object_phrase']==['the','brain']
    return dict(method='Manual Penn Treebank-style POS and main-clause role annotation for this exact prompt, independent of projection scores; not automatic parser output',
        notes=['Body is an NN noun modifier; Which is a determiner, not an adverb.',
               'Getting is a passive auxiliary; bumped is a verbal participle, not an adjective here.',
               'Subject/object groups refer to the main clause. No implicit subject token is invented for getting bumped.',
               'Choice fragments are not labeled clause subjects. Answer: is formatting, not a linguistic verb.',
               'Categories overlap intentionally; their energies cannot be added to obtain a category partition.'],words=words,choice_label_spans=labels)


def select(doc,annotation,key):
    words=annotation['words']; chosen=[]; weights=np.zeros(len(doc['input_ids']),float)
    mode='Equal total weight per word occurrence; split each word across BPE pieces by character overlap.'
    question=lambda w:w['scope']=='question'
    tests={'verbs':lambda w:w['tag'].startswith('VB'), 'lexical_verbs':lambda w:w['lower'] in ['protects','bumped'],
        'auxiliaries':lambda w:w['lower']=='getting', 'subjects':lambda w:question(w) and w['lower']=='system',
        'subject_phrases':lambda w:w['role']=='main_subject_phrase', 'objects':lambda w:question(w) and w['lower']=='brain',
        'object_phrases':lambda w:w['role']=='main_direct_object_phrase', 'nouns':lambda w:w['tag'].startswith('NN'),
        'adjectives':lambda w:w['tag'].startswith('JJ'), 'adverbs':lambda w:w['tag'].startswith('RB'),
        'determiners':lambda w:w['tag'] in ['DT','WDT'], 'prepositions':lambda w:w['tag']=='IN',
        'function_words':lambda w:w['tag'] in ['DT','WDT','IN'] or w['lower']=='getting',
        'lexical_content':lambda w:w['tag'].startswith(('NN','JJ')) or w['lower'] in ['protects','bumped'],
        'other_words':lambda w:w['lower'] not in doc['key_words'], 'question_words':question,
        'choice_words':lambda w:w['scope']=='choice'}
    if key in tests:
        chosen=[w for w in words if tests[key](w)]
        if chosen: weights=np.mean([w['position_weights'] for w in chosen],axis=0)
    elif key in ['high_tfidf','question_high_tfidf']:
        chosen=[w for w in words if w['lower'] in doc['key_words'] and (key=='high_tfidf' or question(w))]
        weights=np.array(doc['key_position_weights'],float)
        if key=='question_high_tfidf': weights*=np.sum([w['position_weights'] for w in chosen],axis=0)>0
        mode='Original word TF-IDF score weights and BPE mapping; renormalize selected positions to one.'
    else:
        lexical=np.sum([w['position_weights'] for w in words],axis=0)>0
        if key=='formatting_tokens': mask=~lexical
        elif key=='punctuation_tokens': mask=np.array([not any(c.isalnum() for c in s) for s in doc['token_strings']])
        elif key=='choice_labels':
            mask=np.zeros(len(weights),bool)
            for a,b in annotation['choice_label_spans']: mask|=np.array([min(b,v)>max(a,u) for u,v in doc['offsets']])
        elif key in ['all_input','unique_input']: mask=np.array(doc['valid_positions'])
        else: raise KeyError(key)
        weights=mask.astype(float)
        if key=='unique_input':
            counts=Counter(i for i,valid in zip(doc['input_ids'],mask) if valid)
            weights=np.array([1/counts[i] if valid else 0 for i,valid in zip(doc['input_ids'],mask)])
        mode='Uniform selected BPE-position weights; the unique-ID control gives equal total weight per distinct ID.'
    weights*=np.array(doc['valid_positions']); supported=bool(weights.sum()>0)
    if supported: weights/=weights.sum()
    positions=np.flatnonzero(weights)
    if chosen: counts=Counter(w['word'] for w in chosen)
    else: counts=Counter(doc['token_strings'][p].replace('\n','[NL]').replace(' ','[SP]') for p in positions)
    display=', '.join(word+(f' (x{count})' if count>1 else '') for word,count in counts.items()) if supported else 'No matching words in this fixed input.'
    return dict(category=key,supported=supported,missing_reason=None if supported else 'Energy is undefined because no matching words occur; do not encode it as zero.',
        display_selection=display,weight_policy=mode,position_weights=weights.tolist(),selected_positions=positions.tolist(),
        selected_token_ids=[doc['input_ids'][p] for p in positions],selected_token_texts=[doc['token_strings'][p] for p in positions],
        selected_words=[{k:v for k,v in w.items() if k!='position_weights'} for w in chosen])


def aggregate():
    records=[]; catalogs=[]; checks=[]
    for model in base.MODELS:
        target=OUT/model; target.mkdir(parents=True,exist_ok=True)
        saved=base.read(INPUTS/model/'inputs.json'); doc=saved['documents'][saved['fixed_index']]; annotation=annotate(doc)
        base.save(target/'linguistic_annotation.json',dict(case_id=doc['id'],full_prompt=doc['text'],**annotation))
        selections={key:select(doc,annotation,key) for key,_,_,_ in CATALOG}; base.save(target/'category_selections.json',selections)
        raw=pd.read_csv(SOURCE/model/'all_rank_token_contributions.csv',keep_default_na=False)
        ids=np.array(sorted(raw.token_id.unique())); index={int(t):i for i,t in enumerate(ids)}; matrix=np.zeros((len(CATALOG),len(ids)),float)
        for j,(key,title,definition,scope) in enumerate(CATALOG):
            sel=selections[key]
            for token,w in zip(doc['input_ids'],sel['position_weights']): matrix[j,index[token]]+=w
            assert np.isclose(matrix[j].sum(),1 if sel['supported'] else 0)
            catalogs.append(dict(model=model,category=key,title=title,definition=definition,scope=scope,supported=sel['supported'],selection=sel['display_selection'],weight_policy=sel['weight_policy']))
        model_rows=[]
        for (layer,site),group in raw.groupby(['layer','module']):
            pivot=group.pivot(index='token_id',columns='rank_percentile',values='token_energy').reindex(ids); energies=matrix@pivot.values
            vocab=group.groupby('rank_percentile').vocabulary_energy.first().reindex(pivot.columns).values
            all_energy=group.groupby('rank_percentile').contribution.sum().reindex(pivot.columns).values
            for j,(key,_,_,_) in enumerate(CATALOG):
                supported=selections[key]['supported']
                if supported: assert np.isclose(energies[j].sum(),1,atol=1e-3)
                for b,p in enumerate(pivot.columns):
                    value=float(energies[j,b]) if supported else None
                    model_rows.append(dict(model=model,layer=int(layer),module=site,category=key,supported=supported,rank_percentile=float(p),energy=value,
                        vocabulary_energy=float(vocab[b]),all_input_energy=float(all_energy[b]),enrichment=value/float(vocab[b]) if supported else None))
                if key=='all_input': assert np.allclose(energies[j],all_energy,atol=1e-6)
                if key in ['verbs','high_tfidf']:
                    if key=='verbs':
                        p=base.ROOT/'preliminary/results/20261210_001123_input_token_projection_verbs_v1'/model/f'layer_{layer:02d}_{site}'/'fixed_input_verb_bins.csv'; field='verb_energy'
                    else:
                        p=INPUTS/model/f'layer_{layer:02d}_{site}'/'input_embedding/native_gradient_all_positions_sigma_neutral/fixed_input_bins.csv'; field='key_energy'
                    error=float(abs(energies[j]-pd.read_csv(p)[field].values).max()); assert error<1e-6
                    checks.append(dict(model=model,layer=int(layer),module=site,control=key,max_absolute_error=error))
        frame=pd.DataFrame(model_rows); frame.to_csv(target/'all_layer_category_rank_curves.csv',index=False)
        frame[frame.rank_percentile.eq(2.5)].to_csv(target/'head5_category_curves.csv',index=False); records+=model_rows
        print(model,'24 category distributions aggregated and verified',flush=True)
    pd.DataFrame(catalogs).to_csv(OUT/'category_catalog.csv',index=False); pd.DataFrame(checks).to_csv(OUT/'validation_checks.csv',index=False)
    return pd.DataFrame(records),catalogs


def plot_category(df,catalogs,key,title,definition,scope,kind):
    fig,axes=base.plt.subplots(2,3,figsize=(18,9),sharey=True)
    whole=df[df.category.eq(key)&df.rank_percentile.eq(2.5)]
    if whole.supported.any():
        values=np.r_[whole.energy.values*100,whole.all_input_energy.values*100,whole.vocabulary_energy.values*100,5] if kind=='energy' else np.r_[whole.enrichment.values,(whole.all_input_energy/whole.vocabulary_energy).values,1]
        ceiling=float(np.nanmax(values))*1.08
    else: ceiling=10 if kind=='energy' else 2
    for col,model in enumerate(base.MODELS):
        entry=next(c for c in catalogs if c['model']==model and c['category']==key)
        for row,site in enumerate(['up_proj','down_proj']):
            a=axes[row,col]; d=df[df.model.eq(model)&df.module.eq(site)&df.category.eq(key)&df.rank_percentile.eq(2.5)].sort_values('layer')
            last=int(d.layer.max())
            if entry['supported']:
                a.plot(d.layer,d.energy*100 if kind=='energy' else d.enrichment,color='tab:green',marker='.',label='Selected category' if kind=='energy' else 'Selected category / vocabulary')
                a.plot(d.layer,d.all_input_energy*100 if kind=='energy' else d.all_input_energy/d.vocabulary_energy,color='tab:blue',ls='--',label='All input positions' if kind=='energy' else 'All input / vocabulary')
                if kind=='energy': a.plot(d.layer,d.vocabulary_energy*100,color='black',ls=':',label='Whole vocabulary')
                a.axhline(5 if kind=='energy' else 1,color='gray',ls=':',label='Approx. equal energy: 5%' if kind=='energy' else 'Equal concentration: 1'); a.legend(fontsize=7)
            else:
                a.text(.5,.5,'No matching words in this input.\nEnergy is undefined; no category curve is drawn.',ha='center',va='center',transform=a.transAxes,fontsize=10)
                a.set_ylim(0,10 if kind=='energy' else 2)
            a.set(title=f'{model} | {site} | layers 0-{last}',xlabel='Layer index (0 = first layer)',ylabel='Energy in highest-ranked 5% of DEUs (%)' if kind=='energy' else 'Energy / whole-vocabulary energy',xlim=(0,last))
            a.set_xticks(sorted(set(range(0,last+1,5))|{last})); a.set_ylim(0,ceiling)
    entry=next(c for c in catalogs if c['category']==key)
    notes=['Category definition: '+definition,'Selection scope: '+scope+'. Items are selected from the text independently of projection scores.',
        'Selected items: '+entry['selection'],'Weight policy: '+entry['weight_policy'],
        'X follows model layers. Y uses the top 5% of DEUs ranked by |native first-order contribution| / sigma independently in each layer for the same fixed ARC input.',
        'Green = selected category; blue dashed = full-input reference; black dotted = vocabulary reference (energy images). Gray = 5% energy or normalized ratio 1.',
        'Columns = models; top = Up detector directions; bottom = Down effector directions. Each image shares a Y scale and shows every layer without smoothing.',
        'Word groups give each occurrence equal total weight and divide it across BPE pieces by character overlap. TF-IDF groups retain original word-score weights.',
        'These are manually reviewed annotations for this exact prompt. Groups overlap; grammatical heads and full subject/object noun phrases have separate images.',
        'Absent categories have undefined energy, not zero. These are static embedding alignments, not contextual grammar activations, cross-layer links or causal pruning evidence.']
    notes=[line for note in notes for line in textwrap.wrap(note,width=185)]
    fig.suptitle(title+(': per-layer category energy' if kind=='energy' else ': per-layer vocabulary-normalized energy'),fontsize=14)
    base.add_reading_guide(fig,notes); fig.savefig(OUT/'figures'/f'{key}_{kind}_by_layer.png',dpi=155); base.plt.close(fig)


def summarize(df):
    rows=[]
    for (model,site,key),d in df[df.rank_percentile.eq(2.5)].groupby(['model','module','category']):
        d=d.sort_values('layer'); supported=bool(d.supported.iloc[0])
        row=dict(model=model,module=site,category=key,layers=len(d),supported=supported,first_energy=None,last_energy=None,max_energy=None,peak_layer=None,depth_energy_rho=None,first_enrichment=None,last_enrichment=None)
        if supported:
            peak=int(d.energy.values.argmax()); row.update(first_energy=float(d.energy.iloc[0]),last_energy=float(d.energy.iloc[-1]),max_energy=float(d.energy.iloc[peak]),peak_layer=int(d.layer.iloc[peak]),depth_energy_rho=float(spearmanr(d.layer,d.energy).statistic),first_enrichment=float(d.enrichment.iloc[0]),last_enrichment=float(d.enrichment.iloc[-1]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'depth_summary.csv',index=False)


def report(catalogs):
    lines=['# Layer-wise token-category projection energy','',
        'Independent grammatical, TF-IDF and formatting category plots for all layers of Qwen3-4B, 8B and official 14B (the earlier proxy for requested 13B), both Up and Down. This uses cached exact-token results and the same fixed ARC input; no new model inference, gradient capture or clustering.','',
        '> Which body system protects the brain from getting bumped?','',
        'The prompt also includes four choices: the circulatory system; the nervous system; the skeletal system; the digestive system; and the Answer: marker.','',
        '## Annotation and measurement','',
        '- Manually reviewed Penn Treebank-style POS tags and explicitly defined main-clause roles are saved per model. This is not automatic tagger/parser output.','- Main subject head: system; full subject phrase: Which body system. Main direct-object head: brain; full object phrase: the brain. Body is an NN noun modifier. Choice fragments do not receive clause-subject roles.','- Getting is a passive auxiliary; bumped is a verbal participle. All four adjectives come from the answer choices. No adverbs occur: these figures show missing data explicitly and CSV energy values are null, not zero.','- Linguistic groups weight word occurrences equally, with character-overlap weights for BPE pieces. Formatting groups weight BPE positions equally; unique-ID control weights each ID equally.','- High TF-IDF uses the original word-score weights and top-five scores plus all cutoff ties (seven words here), from the original background training-prompt IDF. Question-only TF-IDF restricts this same selection and renormalizes.','- Groups intentionally overlap. Their energies must not be added to form an exclusive category partition.','',
        r'With saved category position weights summing to one, $E_{G,\ell,b}=\sum_t w_{G,t}\sum_{i\in B_{\ell,b}}(\hat e_t^Tq_{\ell,i})^2$. All twenty rank bins sum to approximately one for a nonempty category. Figures show the highest-ranked 5% bin in each layer.','',
        r'Directions are ranked by $|c_{\ell,i}|/\sigma_{\ell,i}$ separately in each layer. Token projections do not multiply by singular values. Normalized figures divide by the whole-vocabulary energy on the same directions.','',
        '## Independent figures','',
        '| Category | Scope | Exact selection | Energy by layer | Vocabulary-normalized |','|---|---|---|---|---|']
    for key,title,definition,scope in CATALOG:
        entry=next(c for c in catalogs if c['category']==key); selection=entry['selection'].replace('|','\\|')
        a=f'figures/{key}_energy_by_layer.png'; b=f'figures/{key}_enrichment_by_layer.png'
        lines.append(f'| {title} | {scope} | {selection} | '+(f'[figure]({a})' if (OUT/a).exists() else 'Pending')+' | '+(f'[figure]({b})' if (OUT/b).exists() else 'Pending')+' |')
    lines+=['','## Data and checks','',
        '[Category catalog](category_catalog.csv), [per-layer summaries](depth_summary.csv), [agreement checks](validation_checks.csv). Each model folder preserves word spans, POS/roles, exact BPE IDs/positions/weights, all category distributions over twenty bins in every layer, and their leading-bin subset.','',
        'The all-input curves reconstruct the original averages. Every prior verb curve and original TF-IDF curve is checked within absolute error 1e-6. Supported category weights sum to one and their rank-bin energies sum to one within 1e-3. Empty categories remain null and are excluded from statistics.','',
        '## Interpretation limits','',
        'This is one fixed question. Some categories contain one word, adjectives are choice words, and grammatical roles are question words. It cannot establish a task-wide or POS-wide law. Static token embeddings remain fixed across layers while the basis and ranking change. Curves do not measure contextual syntax, causal importance, DEU dependence or pruning safety.','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--plot-only',action='store_true'); a=p.parse_args(); OUT=a.out; (OUT/'figures').mkdir(parents=True,exist_ok=True)
    base.save(OUT/'status.json',dict(state='aggregating_cached_results'))
    if a.plot_only:
        df=pd.concat([pd.read_csv(OUT/model/'all_layer_category_rank_curves.csv') for model in base.MODELS],ignore_index=True)
        catalogs=pd.read_csv(OUT/'category_catalog.csv',keep_default_na=False).to_dict('records')
    else:
        df,catalogs=aggregate(); summarize(df)
    report(catalogs)
    for j,(key,title,definition,scope) in enumerate(CATALOG):
        for kind in ['energy','enrichment']: plot_category(df,catalogs,key,title,definition,scope,kind)
        report(catalogs); base.save(OUT/'status.json',dict(state='plotting',category=key,completed_categories=j+1,total_categories=len(CATALOG)))
        print(key,'independent figures complete',flush=True)
    base.save(OUT/'status.json',dict(state='complete',models=3,layers_modules=224,categories=len(CATALOG),figures=2*len(CATALOG),mode='CPU aggregation and plotting of cached GPU1 experiment outputs'))
    (OUT/'report_complete').touch()
