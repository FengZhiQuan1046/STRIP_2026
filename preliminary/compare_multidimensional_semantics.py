#!/usr/bin/env python3
"""Independent semantic tests for previously selected DEU planes; no test-based selection."""
import argparse, csv, sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from deu_circuits import MODELS, save, module_map, batch_inputs, forward
from validate_graph_interpretability import get_factors
from core.npz_storage import npz_path
from multidimensional_deu import read, geometry
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=ROOT/'preliminary/results/20261207_222202_multidimensional_deu_v1'
OUT=BASE/'semantic_comparison'
DOMAINS={'weekday':['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'],
         'month':['January','February','March','April','May','June','July','August','September','October','November','December']}
MODES=['joint_plane','best_single','top2_singles','full_group','random_plane_0','random_plane_1','random_plane_2','nonmember_0','nonmember_1','nonmember_2']

def make_cases(tok,smoke=False):
    result=[]
    for domain,names in DOMAINS.items():
        n=len(names); unit='days' if domain=='weekday' else 'months'
        for template in range(5):
            split='train' if template<2 else ('validation' if template==2 else 'test')
            for start in range(n):
                for offset in range(n):
                    if smoke and (start>1 or offset>1): continue
                    rng=np.random.default_rng(2027+100000*template+1000*(domain=='month')+start*n+offset)
                    order=rng.permutation(n).tolist(); labels=list('ABCDEFGHIJKL')[:n]
                    options='\n'.join(f'{label}: {names[i]}' for label,i in zip(labels,order))
                    for twin in (0,1):
                        s=(start+twin)%n; target=(s+offset)%n
                        questions=[f'It is {names[s]}. What {domain} will it be {offset} {unit} later?',
                            f'Start at {names[s]} and move forward by {offset} {unit}. Name the resulting {domain}.',
                            f'{offset} {unit} after {names[s]}, which {domain} is it?',
                            f'A calendar advances {offset} {unit} from {names[s]}. Which {domain} does it reach?',
                            f'Take {names[s]} as the starting {domain}. After a forward shift of {offset} {unit}, select the final {domain}.']
                        prompt=questions[template]+'\n'+options+'\nAnswer:'
                        ids=[tok.encode(label,add_special_tokens=False) for label in labels]
                        if any(len(x)!=1 for x in ids): raise ValueError('Option labels must be single tokens')
                        result.append(dict(id=f'{domain}_{template}_{start}_{offset}_{twin}',domain=domain,task=domain,template=template,split=split,
                            pair=f'{domain}_{template}_{start}_{offset}',cluster=f'{domain}_{start}_{offset}',twin=twin,start=s,offset=offset,
                            semantic_target=target,target=order.index(target),option_order=order,option_ids=[x[0] for x in ids],
                            input_ids=tok.encode(prompt,add_special_tokens=False),prompt=prompt))
    return result

def fit_probe(x,y,train,val,test):
    # Identical linear ridge family and alpha grid for every representation size.
    mean=x[train].mean(0); scale=x[train].std(0).clip(1e-8)
    a=(x-mean)/scale; a=np.c_[a,np.ones(len(a))]; labels=np.arange(int(y.max())+1)
    target=(y[train,None]==labels[None,:]).astype(float)
    best=None
    for alpha in (.01,.1,1.,10.,100.):
        penalty=np.eye(a.shape[1])*alpha; penalty[-1,-1]=0
        weights=np.linalg.solve(a[train].T@a[train]+penalty,a[train].T@target)
        pred=(a@weights).argmax(1); score=float((pred[val]==y[val]).mean())
        if best is None or score>best[0]: best=(score,pred,alpha)
    return dict(validation=best[0],test=float((best[1][test]==y[test]).mean()),alpha=best[2]),best[1]

def difference_interval(values,clusters,seed=22):
    groups=list(dict.fromkeys(clusters)); values=np.asarray(values); clusters=np.asarray(clusters)
    sums=np.array([values[clusters==g].sum() for g in groups]); counts=np.array([(clusters==g).sum() for g in groups])
    if len(groups)<2: return [float(values.mean())]*2
    draws=np.random.default_rng(seed).integers(0,len(groups),(2000,len(groups)))
    stats=sums[draws].sum(1)/counts[draws].sum(1)
    return np.quantile(stats,[.025,.975]).tolist()

@torch.inference_mode()
def record(model,modules,factors,cases,nodes):
    index={n:i for i,n in enumerate(nodes)}; grouped=defaultdict(list)
    for n in nodes: grouped[n[:2]].append(n)
    values=np.zeros((len(cases),len(nodes)),np.float32); choice=np.full((len(cases),12),-1e10,np.float32)
    cursor=[0]; handles=[]
    for key,members in grouped.items():
        right=torch.stack([factors[n][1] for n in members]); columns=[index[n] for n in members]
        def hook(_m,inputs,right=right,columns=columns):
            z=(inputs[0][:,-1].float()@right.T).cpu().numpy(); start=cursor[0]
            values[start:start+len(z),columns]=z
        handles.append(modules[key].register_forward_pre_hook(hook))
    try:
        for start in range(0,len(cases),4):
            cursor[0]=start; batch=cases[start:start+4]; logits=forward(model,batch_inputs(batch,model.device))
            for j,c in enumerate(batch): choice[start+j,:len(c['option_ids'])]=logits[j,c['option_ids']].float().cpu().numpy()
    finally:
        for h in handles: h.remove()
    return values,choice

def evaluate(name,candidates,nodes,data,cases,out,reasoning=False):
    index={n:i for i,n in enumerate(nodes)}; results=[]; configs={}; predictions={}
    domains=list(dict.fromkeys(c.get('domain',c['task']) for c in cases))
    for domain in domains:
        domainmask=np.array([c.get('domain',c['task'])==domain for c in cases]); split=np.array([c['split'] for c in cases])
        y=np.array([c['target'] if reasoning else c['semantic_target'] for c in cases])
        # Reasoning targets have task-dependent vocabularies: each dataset is probed separately.
        train=domainmask&(split=='train'); val=domainmask&(split=='validation'); test=domainmask&(split=='test')
        for ci,c in enumerate(candidates):
            if reasoning and c['row']['task']!=domain: continue
            members=[tuple(n) for n in c['members']]; columns=[index[n] for n in members]; x=data[:,columns]
            basis=np.array(c['basis']); scalar=[]
            for j in range(len(members)):
                metrics,pred=fit_probe(x[:,j:j+1],y,train,val,test); scalar.append((metrics['validation'],j,metrics,pred))
            ranked=sorted(scalar,key=lambda a:(-a[0],a[1])); best=ranked[0][1]; top=[a[1] for a in ranked[:2]]
            representations={'joint_plane':x@basis,'best_single':x[:,best:best+1],
                'top2_singles':x[:,top],'full_group':x}
            matrices={'joint_plane':basis,'best_single':np.eye(len(members))[:,best:best+1],
                'top2_singles':np.eye(len(members))[:,top],'full_group':np.eye(len(members))}
            for seed in range(3):
                r=np.linalg.qr(np.random.default_rng(401+ci*10+seed).normal(size=(len(members),2)))[0]
                representations[f'random_plane_{seed}']=x@r; matrices[f'random_plane_{seed}']=r
                if 'controls' in c and not reasoning:
                    representations[f'nonmember_{seed}']=data[:,[index[tuple(n)] for n in c['controls'][seed]]]
            entries={}; allpred={}
            for mode,features in representations.items():
                metrics,pred=fit_probe(features,y,train,val,test); entries[mode]=metrics; allpred[mode]=pred
                predictions[f'{domain}_{c["key"]}_{mode}']=pred[test]
            testids=np.where(test)[0]; clusters=[cases[i].get('cluster',cases[i]['id']) for i in testids]
            comparisons={}
            for mode in entries:
                if mode=='joint_plane': continue
                delta=(allpred['joint_plane'][test]==y[test]).astype(float)-(allpred[mode][test]==y[test]).astype(float)
                comparisons[mode]=dict(difference=float(delta.mean()),ci95=difference_interval(delta,clusters))
            row=dict(domain=domain,candidate=c['key'],source_task=c['row']['task'],layer=c['row']['layer'],module=c['row']['module'],
                n_train=int(train.sum()),n_validation=int(val.sum()),n_test=int(test.sum()),classes=int(y[domainmask].max()+1),
                best_single=members[best],top2=[members[i] for i in top],singletons=[dict(node=members[a[1]],metrics=a[2]) for a in scalar],metrics=entries,comparisons=comparisons,
                test_case_ids=[cases[i]['id'] for i in testids])
            results.append(row); configs[(domain,c['key'])]=dict(matrices=matrices,best=best,top=top)
        print(name,domain,'probe complete',flush=True)
        save(out/('reasoning_probes.json' if reasoning else 'semantic_probes.json'),results)
    np.savez_compressed(npz_path(out/('reasoning_predictions.npz' if reasoning else 'semantic_predictions.npz')),**predictions)
    return results,configs

@torch.inference_mode()
def interventions(model,modules,factors,candidates,cases,data,nodes,configs,out,smoke=False):
    index={n:i for i,n in enumerate(nodes)}; results=[]
    for c in candidates:
        for domain in DOMAINS:
            recipients=[i for i,a in enumerate(cases) if a['domain']==domain and a['split']=='test' and a['twin']==0]
            # Fixed, label-independent subsample, balanced across unseen templates where possible.
            rng=np.random.default_rng(667); recipients=sorted(rng.choice(recipients,min(48,len(recipients)),replace=False).tolist())
            idmap={a['id']:i for i,a in enumerate(cases)}; donors=[idmap[cases[i]['id'][:-1]+'1'] for i in recipients]
            wanted=[cases[i]['target'] for i in donors]; original=[cases[i]['target'] for i in recipients]
            members=[tuple(n) for n in c['members']]; config=configs[(domain,c['key'])]
            specs={mode:(members,b) for mode,b in config['matrices'].items()}
            for seed,control in enumerate(c['controls']):
                control=[tuple(n) for n in control]; specs[f'nonmember_{seed}']=(control,np.eye(len(control)))
            specs['self_patch']=(members,np.array(c['basis']))
            # Rotation of the very same plane must preserve the intervention, up to numerical error.
            angle=.731; r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            specs['rotated_joint_plane']=(members,np.array(c['basis'])@r)
            per_mode={}; clean_choice=None
            for mode,(group,b) in specs.items():
                key=group[0][:2]; left=torch.stack([factors[n][0] for n in group],dim=1); right=torch.stack([factors[n][1] for n in group])
                b=torch.tensor(b,device=model.device,dtype=torch.float32)
                donor_z=torch.tensor(data[donors][:,[index[n] for n in group]],device=model.device)
                answers=[]
                for start in range(0,len(recipients),4):
                    ids=recipients[start:start+4]; batch=[cases[i] for i in ids]
                    def patch(_m,inputs,output):
                        z=inputs[0][:,-1].float()@right.T
                        desired=z if mode=='self_patch' else donor_z[start:start+len(z)]
                        delta=((desired-z)@b)@b.T
                        changed=output.clone(); changed[:,-1]=(output[:,-1].float()+delta@left.T).to(output.dtype)
                        return changed
                    handle=modules[key].register_forward_hook(patch)
                    try: logits=forward(model,batch_inputs(batch,model.device))
                    finally: handle.remove()
                    answers.extend([logits[j,a['option_ids']].float().cpu().numpy() for j,a in enumerate(batch)])
                choice=np.stack(answers); gap=choice[np.arange(len(choice)),wanted]-choice[np.arange(len(choice)),original]
                per_mode[mode]=dict(gap=gap,pred=choice.argmax(1))
            clean=per_mode['self_patch']; clusters=[cases[i]['cluster'] for i in recipients]
            for mode,a in per_mode.items():
                shift=a['gap']-clean['gap']; success=a['pred']==np.array(wanted)
                delta=shift-(per_mode['best_single']['gap']-clean['gap'])
                # Restricted subset is prespecified: recipient correct and donor correct before patching.
                eligible=[bool(clean['pred'][j]==original[j] and cases[donors[j]]['clean_correct']) for j in range(len(recipients))]
                record=dict(candidate=c['key'],domain=domain,mode=mode,n=len(shift),mean_shift=float(shift.mean()),
                    shift_ci95=difference_interval(shift,clusters),delta_vs_best_single=float(delta.mean()),
                    delta_ci95=difference_interval(delta,clusters),donor_answer_rate=float(success.mean()),
                    eligible_count=int(sum(eligible)),eligible_donor_rate=float(success[eligible].mean()) if any(eligible) else None,
                    case_ids=[cases[i]['id'] for i in recipients],donor_ids=[cases[i]['id'] for i in donors],
                    clusters=clusters,per_case_shift=shift.tolist(),per_case_donor_success=success.tolist(),eligible=eligible)
                results.append(record)
            save(out/'semantic_interventions.json',results)
            save(out/'status.json',dict(state='semantic_interventions',candidate=c['key'],domain=domain,completed=len(results)))
            print(c['key'],domain,'semantic interventions complete',flush=True)
    return results

def prepare_controls(candidates,modules):
    union={tuple(n) for c in candidates for n in c['members']}
    for ci,c in enumerate(candidates):
        members=[tuple(n) for n in c['members']]; key=members[0][:2]
        pool=[(*key,j) for j in range(min(modules[key].weight.shape)) if (*key,j) not in union]
        c['controls']=[ [pool[j] for j in np.random.default_rng(871+ci*10+seed).choice(len(pool),len(members),replace=False)] for seed in range(3)]
    return candidates

@torch.inference_mode()
def run(name,smoke=False):
    out=OUT/name if not smoke else OUT/'smoke'; out.mkdir(parents=True,exist_ok=True)
    candidates=read(BASE/name/'selected_candidates.json')
    if smoke: candidates=candidates[:1]
    meta=read(ROOT/'preliminary/results/20261207_151925_reasoning_deu_graph_adaptive'/name/'metadata.json')
    save(out/'metadata.json',dict(model='Qwen/'+name,revision=meta['revision'],source=str(BASE/name),device='physical GPU1',training_templates=[0,1],validation_templates=[2],test_templates=[3,4],causal_pair_cap=48,bootstrap_replicates=2000,smoke=smoke))
    tok=AutoTokenizer.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False); modules=module_map(model,('up_proj','down_proj')); candidates=prepare_controls(candidates,modules)
    save(out/'candidate_axes.json',candidates); cases=make_cases(tok,smoke)
    nodes=sorted({tuple(n) for c in candidates for group in [c['members'],*c['controls']] for n in group})
    factors=get_factors(modules,nodes,model.device)
    save(out/'status.json',dict(state='recording',cases=len(cases),candidates=len(candidates)))
    data,choice=record(model,modules,factors,cases,nodes)
    for i,a in enumerate(cases): a['clean_correct']=bool(choice[i].argmax()==a['target'])
    save(out/'cases.json',cases); save(out/'activation_axes.json',dict(nodes=nodes))
    np.savez_compressed(npz_path(out/'activations.npz'),detectors=data,option_logits=choice)
    probes,configs=evaluate(name,candidates,nodes,data,cases,out)
    # Re-evaluate geometry of the exact existing planes on the controlled semantic distribution.
    geometric=[]
    for c in candidates:
        x=data[:,[nodes.index(tuple(n)) for n in c['members']]]@np.array(c['basis'])
        for domain in DOMAINS:
            cal=np.array([a['domain']==domain and a['split']!='test' for a in cases]); test=np.array([a['domain']==domain and a['split']=='test' for a in cases])
            g,_,_,_=geometry(x[cal],x[test]); geometric.append(dict(candidate=c['key'],domain=domain,**g))
    save(out/'semantic_geometry.json',geometric)
    interventions(model,modules,factors,candidates,cases,data,nodes,configs,out,smoke)
    if not smoke:
        source=ROOT/'preliminary/results/20261207_201758_graph_interpretability'/name
        rcases=read(source/'cases.json'); counts=defaultdict(int)
        for a in rcases:
            if a['split']=='calibration':
                key=a['task']; a['split']='train' if counts[key]<16 else 'validation'; counts[key]+=1
        rnodes=[tuple(n) for n in read(source/'activation_axes.json')['nodes']]
        rdata=np.load(npz_path(source/'activation.npz'))['detectors']
        evaluate(name,candidates,rnodes,rdata,rcases,out,reasoning=True)
    else:
        rows=read(out/'semantic_interventions.json')
        for domain in DOMAINS:
            joint=next(a for a in rows if a['domain']==domain and a['mode']=='joint_plane')
            rotated=next(a for a in rows if a['domain']==domain and a['mode']=='rotated_joint_plane')
            assert np.max(np.abs(np.array(joint['per_case_shift'])-rotated['per_case_shift']))<.15
        print('GPU semantic smoke test passed',flush=True)
    save(out/'status.json',dict(state='complete')); report()

def report():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=['# Does a DEU group reveal more semantic structure than a single DEU?','','This extension tests fixed candidates from 20261207_222202_multidimensional_deu_v1. It does not redefine interpretability as accuracy. The evidence is semantic decodability, semantic-specific causal transfer, dimensionality controls and the original paper-aligned geometry. A negative or mixed result is retained.','','## Prespecified protocol','','- Three checkpoints: Qwen3-4B, Qwen3-8B and Qwen3-14B (the preceding experiment\'s proxy for the requested 13B). All 16 selected task/module candidates are evaluated without selecting candidates by new test outcomes.','- Controlled variables: resulting weekday (7 classes) and resulting month (12 classes) after a modular calendar shift. Ground truth follows calendar arithmetic, without keyword or model-judge labels. Two training templates, one validation template and two unseen test templates share arithmetic combinations: this tests template generalization, not unseen arithmetic combinations.','- Each matched pair changes only the starting weekday/month; offset, question template and option order remain fixed. Options are independently permuted per template/arithmetic pair using fixed seeds; each recipient/donor pair shares its order. Test templates also use new option permutations. These are linguistic-template and ground-truth controls, not a claim of complete nuisance elimination.','- Every representation uses a standardized linear ridge classifier with the same validation-selected alpha grid. Best single and top-two original group members are ranked on validation accuracy; test labels never choose members, alpha or candidates. full_group has more dimensions; joint_plane vs top2_singles and random_plane are the equal-dimensional comparisons.','- Three random 2D planes are drawn inside the group. Three nonmember groups have matching layer/module/member count, excluding all selected candidate members; they are size controls, not singular-value/energy-matched controls. Their full-dimensional probes and patches test group specificity relative to other directions outside the selected candidate union; some controls can belong to other parts of the original graph.','- Causal donor patching transplants signed coefficients at the final prompt token. Up to 48 matched pairs per domain/candidate are sampled using a fixed seed, across unseen templates. Positive donor-minus-recipient logit shift is the primary directional outcome. The single-DEU causal comparator is selected by validation semantic-decoding accuracy, not optimized for causal effect. Donor-answer rate and a subset where both clean answers are correct are also retained.','- Paired 95% percentile-bootstrap intervals resample arithmetic-pair clusters (2,000 replicates), pooling duplicate templates/twins within clusters. These are pointwise exploratory intervals, without correction across candidates/domains; positive intervals are evidence on these data, not a universal proof.','- Identity self-patching provides the clean baseline. Rotating the same two-dimensional plane by 0.731 radians should preserve the intervention. This verifies implementation invariance, rather than assessing a different pruning strategy.','- The eight original reasoning datasets are additionally re-probed with 16 training / 16 validation / 32 test cases per task, using their original answer-option labels. Those results are answer-information diagnostics, not an independent semantic-interpretability definition.','- All cases, selected members, predictions, individual intervention outcomes, confidence intervals and local geometry are retained. NPZ arrays use the central ignored npz_artifacts directory.','','## Results','']
    for name in MODELS:
        out=OUT/name
        if not (out/'semantic_probes.json').exists():
            lines += [f'### {name}','','Pending.','']; continue
        state=read(out/'status.json') if (out/'status.json').exists() else {}
        probes=read(out/'semantic_probes.json'); causal=read(out/'semantic_interventions.json') if (out/'semantic_interventions.json').exists() else []
        fig,axes=plt.subplots(2,2,figsize=(15,9))
        for col,domain in enumerate(DOMAINS):
            rows=[r for r in probes if r['domain']==domain]; x=np.arange(len(rows))
            for mode,marker,label in [('joint_plane','o','Joint plane (2D)'),('best_single','s','Validation-best DEU (1D)'),('top2_singles','^','Top two DEUs (2D)'),('full_group','x','Full local group (kD)')]:
                axes[0,col].plot(x,[r['metrics'][mode]['test'] for r in rows],marker=marker,label=label)
            axes[0,col].axhline(1/len(DOMAINS[domain]),color='gray',ls=':',label='Uniform chance')
            axes[0,col].set(title=domain.capitalize()+' semantic decoding',xlabel='Candidate index',ylabel='Held-out semantic class accuracy',ylim=(0,1))
            for mode,marker,label in [('joint_plane','o','Joint plane'),('best_single','s','Best DEU'),('top2_singles','^','Top two DEUs'),('random_plane_0','x','Random 2D plane (seed 0)')]:
                y=[]
                for r in rows:
                    a=next((a for a in causal if a['candidate']==r['candidate'] and a['domain']==domain and a['mode']==mode),None)
                    y.append(a['mean_shift'] if a else np.nan)
                axes[1,col].plot(x,y,marker=marker,label=label)
            axes[1,col].axhline(0,color='gray',lw=.5); axes[1,col].set(title=domain.capitalize()+' directional patching',xlabel='Candidate index',ylabel='Mean donor-minus-recipient logit change')
        axes[0,0].legend(fontsize=8); axes[1,0].legend(fontsize=8)
        add_reading_guide(fig,['Each candidate is a fixed task-graph / layer / Up-or-Down local DEU group; indices follow candidate_axis.json.',
            'Top x: candidate index. Top y: accuracy for the known resulting weekday/month on unseen question templates.',
            'Joint plane uses the original two PCA directions. Best DEU is selected only on validation; top two DEUs use two original axes.',
            'Full local group uses every selected member (k dimensions); the dotted gray line is uniform random classification accuracy.',
            'Bottom x: same candidate index. Bottom y: positive logit change moves the answer toward the calendar-correct donor result.',
            'Random 2D plane uses two orthogonal random directions inside the same group; seed 0 is shown here; all three seeds are retained.',
            'Markers identify methods, not significance. Identity patches, nonmember controls and paired intervals are in the raw JSON and report.'])
        fig.suptitle(name+' — semantic comparison of grouped and individual DEUs'); fig.savefig(out/'semantic_comparison.png',dpi=160); plt.close(fig)
        # Direct improvement panels with paired intervals avoid inferring differences from separate curves.
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        table=[]
        for i,r in enumerate(probes):
            delta=r['comparisons']['best_single']; axes[0].errorbar(i,delta['difference'],yerr=[[max(0,delta['difference']-delta['ci95'][0])],[max(0,delta['ci95'][1]-delta['difference'])]],fmt='o',color='tab:blue')
            a=next((a for a in causal if a['candidate']==r['candidate'] and a['domain']==r['domain'] and a['mode']=='joint_plane'),None)
            if a:
                axes[1].errorbar(i,a['delta_vs_best_single'],yerr=[[max(0,a['delta_vs_best_single']-a['delta_ci95'][0])],[max(0,a['delta_ci95'][1]-a['delta_vs_best_single'])]],fmt='o',color='tab:orange')
            table.append(dict(index=i,domain=r['domain'],candidate=r['candidate']))
        for ax in axes: ax.axhline(0,color='gray',lw=1); ax.set_xlabel('Domain/candidate row index (comparison_axis.json)')
        axes[0].set(title='Semantic decoding advantage',ylabel='Joint accuracy minus validation-best single DEU')
        axes[1].set(title='Directional intervention advantage',ylabel='Joint logit shift minus best-single logit shift')
        add_reading_guide(fig,['Each point is one weekday/month and fixed-candidate comparison; row IDs are in comparison_axis.json.',
            'Left y: semantic test accuracy improvement of the joint 2D plane over the validation-selected single original DEU.',
            'Right y: improvement in donor-directed answer-logit shift on the same paired test cases.',
            'Blue points denote accuracy differences; orange points denote logit-shift differences. Bars show paired cluster-bootstrap 95% intervals.',
            'The gray horizontal line is zero advantage. Intervals are exploratory and uncorrected across comparisons.'])
        fig.savefig(out/'joint_vs_single_intervals.png',dpi=160); plt.close(fig)
        save(out/'comparison_axis.json',table); save(out/'candidate_axis.json',list(dict.fromkeys(r['candidate'] for r in probes)))
        baseline_cases=read(out/'cases.json')
        competence={}
        for domain in DOMAINS:
            validation=[a for a in baseline_cases if a['domain']==domain and a['split']=='validation']
            advantage=np.array([a['clean_correct'] for a in validation],float)-1/len(DOMAINS[domain])
            interval=difference_interval(advantage,[a['cluster'] for a in validation])
            competence[domain]=dict(validation_accuracy=float(advantage.mean()+1/len(DOMAINS[domain])),chance=1/len(DOMAINS[domain]),advantage_ci95=interval,above_chance=interval[0]>0)
        save(out/'model_competence.json',competence)
        evidence=[]
        for r in probes:
            local={a['mode']:a for a in causal if a['candidate']==r['candidate'] and a['domain']==r['domain']}
            differences={}
            if 'joint_plane' in local:
                joint=local['joint_plane']
                for mode,control in local.items():
                    values=np.array(joint['per_case_shift'])-np.array(control['per_case_shift'])
                    differences[mode]=dict(mean=float(values.mean()),ci95=difference_interval(values,joint['clusters']))
            basic=r['comparisons']['best_single']['ci95'][0]>0 and differences.get('best_single',{}).get('ci95',[-1])[0]>0
            controls=[f'random_plane_{i}' for i in range(3)]+[f'nonmember_{i}' for i in range(3)]
            specificity=basic and all(r['comparisons'].get(mode,{}).get('ci95',[-1])[0]>0 and differences.get(mode,{}).get('ci95',[-1])[0]>0 for mode in controls)
            evidence.append(dict(candidate=r['candidate'],domain=r['domain'],joint_over_single_evidence=basic,group_specificity_evidence=specificity,competence_gated_support=bool(specificity and competence[r['domain']]['above_chance']),causal_paired_differences=differences))
        save(out/'evidence_summary.json',evidence)
        comparators=['best_single','top2_singles']+[f'random_plane_{i}' for i in range(3)]+[f'nonmember_{i}' for i in range(3)]
        fig,axes=plt.subplots(2,2,figsize=(16,10))
        for col,domain in enumerate(DOMAINS):
            domain_rows=[r for r in probes if r['domain']==domain]
            dec=np.array([[r['comparisons'].get(mode,{}).get('difference',np.nan) for mode in comparators] for r in domain_rows])
            caus=np.full(dec.shape,np.nan)
            for i,r in enumerate(domain_rows):
                e=next(e for e in evidence if e['candidate']==r['candidate'] and e['domain']==domain)
                for j,mode in enumerate(comparators): caus[i,j]=e['causal_paired_differences'].get(mode,{}).get('mean',np.nan)
            for row,values,label in [(0,dec,'Accuracy difference'),(1,caus,'Directional logit-shift difference')]:
                limit=max(float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0,.01)
                cmap=plt.get_cmap('coolwarm').copy(); cmap.set_bad('#999999')
                im=axes[row,col].imshow(values,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
                axes[row,col].set_xticks(range(len(comparators)),comparators,rotation=40,ha='right',fontsize=8)
                axes[row,col].set_yticks(range(len(domain_rows))); axes[row,col].set_ylabel('Candidate index (candidate_axis.json)')
                axes[row,col].set_title(domain.capitalize()+' — joint plane minus comparator')
                fig.colorbar(im,ax=axes[row,col],label=label,use_gridspec=False)
        add_reading_guide(fig,['Each heatmap row is a fixed candidate; columns identify the comparison method. All values subtract that method from the joint plane.',
            'Top color bars: held-out semantic accuracy difference. Bottom color bars: paired donor-directed logit-shift difference.',
            'Red means the joint plane performs better; blue means the comparator performs better; white means approximately equal.',
            'best_single is one validation-selected DEU; top2_singles uses the two highest-ranked original DEUs (two dimensions).',
            'random_plane_0/1/2 are three independent random two-dimensional planes inside the group.',
            'nonmember_0/1/2 are three same-layer/module groups with the same member count, outside the selected-candidate union.',
            'Gray cells are pending or unavailable. Colors show effect sizes, not significance; intervals are retained in evidence_summary.json.'])
        fig.savefig(out/'dimension_and_membership_controls.png',dpi=160); plt.close(fig)
        wins=sum(r['comparisons']['best_single']['ci95'][0]>0 for r in probes)
        complete_causal=[a for a in causal if a['mode']=='joint_plane']; causalwins=sum(a['delta_ci95'][0]>0 for a in complete_causal)
        baseline_cases=read(out/'cases.json')
        baseline_text='; '.join(f'{domain}: {np.mean([a["clean_correct"] for a in baseline_cases if a["domain"]==domain and a["split"]=="test"]):.3f}' for domain in DOMAINS)
        lines += [f'### {name}','',f'Run status: `{state}`. Figures can contain pending entries until completion.', '', f'Clean-model held-out option accuracy: {baseline_text}.', '', f'Semantic-decoding comparisons with pointwise positive joint-minus-single intervals: **{wins}/{len(probes)}**. Directional-patching comparisons with positive joint-minus-single intervals: **{causalwins}/{len(complete_causal)}**. These counts do not account for multiple comparisons.','',f'Both semantic-decoding and causal advantage over the selected single DEU: **{sum(e["joint_over_single_evidence"] for e in evidence)}/{len(probes)}**. Also exceeding all three random-plane and all three nonmember controls on both outcomes: **{sum(e["group_specificity_evidence"] for e in evidence)}/{len(probes)}**. Validation competence above chance: {competence}. See [paired evidence details]({name}/evidence_summary.json).', '',f'![Semantic comparisons]({name}/semantic_comparison.png)','',f'![Paired differences]({name}/joint_vs_single_intervals.png)', '', f'![Dimension and membership controls]({name}/dimension_and_membership_controls.png)','',f'Raw [semantic probes]({name}/semantic_probes.json), [interventions]({name}/semantic_interventions.json), [controlled-distribution geometry]({name}/semantic_geometry.json), and [reasoning answer probes]({name}/reasoning_probes.json).','']
    lines += ['## Interpretation','','Calendar interventions are inconclusive if the clean model cannot reliably answer the controlled questions under forced option-logit scoring. A competence safeguard, added after observing the initial 4B baseline, checks whether the validation accuracy-minus-chance cluster-bootstrap interval is positive; this is reported separately in model_competence.json and must not be described as preregistered. Low baseline performance does not establish that the graph lacks semantic information.','', 'Evidence for a more informative multidimensional semantic representation requires joint decoding to improve over the selected single DEU, directional patching to outperform that single DEU, and equal-dimensional controls to fail to explain the advantage. Even that is restricted to the tested concept, distribution and local group. A single DEU may already encode a multiclass variable; linear-probe failure does not prove it lacks all information. No automatic claim that the whole cross-layer graph is interpretable, all members are individually uninterpretable, or all nonmembers are safe to prune is made.','']
    (OUT/'report.md').write_text('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=MODELS); p.add_argument('--report',action='store_true'); p.add_argument('--smoke',action='store_true'); a=p.parse_args(); torch.set_num_threads(8)
    if a.report: report()
    else: run(a.model,a.smoke)
