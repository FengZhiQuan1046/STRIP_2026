#!/usr/bin/env python3
"""Paper-aligned local multidimensional geometry and held-out subspace patching."""
import argparse, csv, json, sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preliminary'),str(ROOT/'reference/NaNA_reproduce')]
from core.npz_storage import npz_path
from deu_circuits import MODELS, TASKS, save, predict, module_map
from validate_graph_interpretability import get_factors
from deu_plot_layout import add_reading_guide
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PAPER='https://proceedings.iclr.cc/paper_files/paper/2025/file/d3221cdb27e49d9c1cd35ad254feccfe-Paper-Conference.pdf'
OUT=ROOT/'preliminary/results/20261207_222202_multidimensional_deu_v1'

def read(p): return json.loads(p.read_text())
def mi(x,bins=40):
    q=np.minimum(np.maximum(((x+3)*bins/6).astype(int),0),bins-1)
    h=np.bincount(q[:,0]*bins+q[:,1],minlength=bins*bins).reshape(bins,bins).astype(float)
    h/=h.sum(); independent=h.sum(0)[None,:]*h.sum(1)[:,None]; nz=h>0
    return float(np.sum(h[nz]*np.log(h[nz]/independent[nz])))

def geometry(cal,test,angles=1000):
    # Isotropic normalization, never per-axis whitening (which changes the geometry).
    mean=cal.mean(0); scale=max(np.sqrt(((cal-mean)**2).sum(1).mean()/2),1e-10)
    a=(cal-mean)/scale; b=(test-mean)/scale
    theta=np.linspace(0,np.pi/2,angles,endpoint=False)
    curves=[]
    for t in theta:
        r=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        curves.append(mi(a@r))
    best=int(np.argmin(curves)); t=theta[best]; r=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    # Finite-search lower bound on M_epsilon: explicit directions and translations.
    epsilons=[.05,.1,.2]; winners={e:(-1,None,None) for e in epsilons}
    for t in np.linspace(0,np.pi,128,endpoint=False):
        v=np.array([np.cos(t),np.sin(t)]); p=a@v
        offsets=np.quantile(-p,np.linspace(0,1,65))
        z=p[:,None]+offsets; rms=np.sqrt((z*z).mean(0)).clip(1e-10)
        for e in epsilons:
            values=(np.abs(z)<e*rms).mean(0); i=int(values.argmax())
            if values[i]>winners[e][0]: winners[e]=(float(values[i]),v, float(offsets[i]))
    result=dict(S_cal=float(curves[best]),S_test_fixed=mi(b@r),theta=float(theta[best]),n_cal=len(a),n_test=len(b))
    # Same-size Gaussian reference quantifies finite sample histogram bias; not a p-value.
    rng=np.random.default_rng(923)
    gaussian=rng.normal(size=a.shape); _,s,vh=np.linalg.svd(a,full_matrices=False)
    gaussian=gaussian@np.diag(s/np.sqrt(len(a)))@vh
    result['gaussian_MI_at_selected_rotation']=mi(gaussian@r)
    for e,(value,v,c) in winners.items():
        z=b@v+c; threshold=e*np.sqrt(np.mean(z*z))
        result[f'M{e}_cal']=value; result[f'M{e}_test_fixed']=float((np.abs(z)<threshold).mean())
    result['rank_score_cal']=result['S_cal']*(1-result['M0.1_cal'])
    return result,np.array(curves),a,b

def controls():
    rng=np.random.default_rng(42); n=2048
    angle=rng.uniform(0,2*np.pi,2*n)
    circle=np.c_[np.cos(angle),np.sin(angle)]+rng.normal(0,.01,(2*n,2))
    gaussian=rng.normal(size=(2*n,2)); gaussian[:,0]*=2
    mixture=rng.normal(size=(2*n,2)); mixture[rng.random(2*n)<.5,1]=0
    return {name:geometry(x[:n],x[n:])[0] for name,x in [('circle',circle),('independent_gaussian',gaussian),('line_mixture',mixture)]}

def analyze(name):
    out=OUT/name; out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'preliminary/results/20261207_201758_graph_interpretability'/name
    graph=ROOT/'preliminary/results/20261207_151925_reasoning_deu_graph_adaptive'/name
    cases=read(source/'cases.json'); nodes=[tuple(n) for n in read(source/'activation_axes.json')['nodes']]
    index={n:i for i,n in enumerate(nodes)}; data=np.load(npz_path(source/'activation.npz'))['detectors'].astype(float)
    cal=np.array([c['split']=='calibration' for c in cases]); rows=[]; candidates=[]; arrays={}; examples=[]
    save(out/'provenance.json',dict(model=name,source=str(source),graph=str(graph),cases=len(cases),calibration=int(cal.sum()),test=int((~cal).sum()),paper=PAPER))
    for task,item in read(graph/'tasks.json').items():
        groups=defaultdict(list)
        for n in item['task_graph']['nodes']: groups[tuple(n[:2])].append(tuple(n))
        for (layer,site),members in sorted(groups.items()):
            if len(members)<2: continue
            x=data[:,[index[n] for n in members]]; mean=x[cal].mean(0)
            _,s,vh=np.linalg.svd(x[cal]-mean,full_matrices=False)
            if s[1]<max(s[0],1)*1e-8: continue
            fraction=s*s/max((s*s).sum(),1e-20)
            for pair in [(0,1)]+([(1,2)] if len(s)>=3 and s[2]>s[0]*1e-8 else []):
                basis=vh[list(pair)].T; points=(x-mean)@basis
                result,curve,a,b=geometry(points[cal],points[~cal])
                key=f'{task}_L{layer}_{site}_PC{pair[0]+1}{pair[1]+1}'
                row=dict(task=task,layer=layer,module=site,pair=f'{pair[0]+1},{pair[1]+1}',members=len(members),variance_fraction=float(fraction[list(pair)].sum()),**result)
                rows.append(row); arrays[key+'_points']=points.astype(np.float32); arrays[key+'_mi_curve']=curve.astype(np.float32)
                candidates.append(dict(key=key,row=row,members=members,basis=basis.tolist()))
        save(out/'status.json',dict(state='geometry_running',task=task,local_planes=len(rows)))
        print(name,task,'geometry complete',len(rows),flush=True)
    with (out/'local_geometry.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(npz_path(out/'geometry.npz'),**arrays)
    selected=[]
    for task in TASKS:
        for site in ('up_proj','down_proj'):
            options=[c for c in candidates if c['row']['task']==task and c['row']['module']==site]
            if options: selected.append(max(options,key=lambda c:c['row']['rank_score_cal']))
    save(out/'selected_candidates.json',selected)
    save(out/'local_candidate_axes.json',candidates)
    save(out/'cases.json',cases)
    # Preserve per-case projected points and actual prompt/answer evidence; no keyword-label judge.
    for c in selected:
        p=arrays[c['key']+'_points']; scores=np.linalg.norm(p,axis=1)
        ids=np.where(~cal)[0]; ids=ids[np.argsort(scores[ids])[-8:][::-1]]
        examples.append(dict(candidate=c['key'],examples=[dict(id=cases[i]['id'],task=cases[i]['task'],prompt=cases[i]['prompt'],response=cases[i]['response'],coordinates=p[i].tolist()) for i in ids]))
    save(out/'activation_examples.json',examples)
    causal(name,selected,cases,graph,out)
    save(out/'status.json',dict(state='complete'))
    report()

@torch.inference_mode()
def causal(name,selected,cases,graph,out):
    meta=read(graph/'metadata.json')
    model=AutoModelForCausalLM.from_pretrained('Qwen/'+name,revision=meta['revision'],cache_dir=ROOT.parent/'cache',local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False); modules=module_map(model,('up_proj','down_proj'))
    nodes=sorted(set(tuple(n) for c in selected for n in c['members']))
    factors=get_factors(modules,nodes,model.device); results=[]; raw={}
    for ci,c in enumerate(selected):
        members=[tuple(n) for n in c['members']]; key=members[0][:2]
        left=torch.stack([factors[n][0] for n in members],dim=1); right=torch.stack([factors[n][1] for n in members])
        test=[a for a in cases if a['split']=='test' and a['task']==c['row']['task']]
        recipient=[]; donor=[]
        for i,a in enumerate(test):
            choices=[b for b in test if b['target']!=a['target'] and b['option_ids']==a['option_ids']]
            if choices: recipient.append(a); donor.append(choices[i%len(choices)])
        if not recipient: continue
        clean,_=predict(model,modules,factors,recipient,('drop',[]),4)
        captured=[]
        def capture(_m,inputs): captured.append((inputs[0][:,-1].float()@right.T).detach())
        handle=modules[key].register_forward_pre_hook(capture)
        predict(model,modules,factors,donor,('drop',[]),4); handle.remove(); donor_z=torch.cat(captured)
        basis=torch.tensor(c['basis'],device=model.device,dtype=torch.float32)
        rng=np.random.default_rng(912+ci); random=np.linalg.qr(rng.normal(size=(len(members),2)))[0]
        modes={'joint_PC_plane':basis,'PC_axis_1':basis[:,:1],'PC_axis_2':basis[:,1:2],
               'random_plane':torch.tensor(random,device=model.device,dtype=torch.float32),'full_local_group':torch.eye(len(members),device=model.device),'self_patch':basis}
        # Every original member is tested; the strongest test singleton is an explicitly optimistic comparator.
        modes.update({f'DEU_{j}':torch.eye(len(members),device=model.device)[:,j:j+1] for j in range(len(members))})
        ri=torch.arange(len(recipient)); target=torch.tensor([a['option_ids'][a['target']] for a in recipient]); desired=torch.tensor([a['option_ids'][b['target']] for a,b in zip(recipient,donor)])
        clean_gap=(clean[ri,desired]-clean[ri,target]).float().numpy()
        for mode,b in modes.items():
            cursor=[0]
            def patch(_m,inputs,output):
                z=inputs[0][:,-1].float()@right.T; n=len(z); start=cursor[0]; cursor[0]+=n
                wanted=z if mode=='self_patch' else donor_z[start:start+n]
                delta=((wanted-z)@b)@b.T
                changed=output.clone(); changed[:,-1]=(output[:,-1].float()+delta@left.T).to(output.dtype)
                return changed
            handle=modules[key].register_forward_hook(patch)
            changed,_=predict(model,modules,factors,recipient,('drop',[]),4); handle.remove()
            shift=(changed[ri,desired]-changed[ri,target]).float().numpy()-clean_gap
            record=dict(candidate=c['key'],mode=mode,n=len(shift),mean_donor_logit_shift=float(shift.mean()),standard_error=float(shift.std(ddof=1)/np.sqrt(len(shift))),case_ids=[a['id'] for a in recipient],donor_ids=[a['id'] for a in donor],per_case_shift=shift.tolist())
            results.append(record); raw[c['key']+'_'+mode]=shift
        save(out/'causal_results.json',results); np.savez_compressed(npz_path(out/'causal.npz'),**raw)
        save(out/'status.json',dict(state='causal_running',candidate=c['key'],completed=ci+1,total=len(selected)))
        print(name,c['key'],'patching complete',flush=True)
    del model
    torch.cuda.empty_cache()

def report():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=['# Multidimensional DEU analysis','',f'Primary source: [Engels et al., ICLR 2025]({PAPER}), Definitions 2–3 and Appendix B.2.','',
    '## Semantic group-versus-single comparison','', '[Controlled semantic tests, matched controls and paired-interval figures](semantic_comparison/report.md). This extension is reported separately and preserves the original results.','',
    '## What is being tested','',
    'A feature is irreducible if no orthogonal rotation and translation decomposes its distribution into independent blocks or a disjoint lower-dimensional mixture. This is a geometric definition, not an automatic semantic-interpretability certificate. Semantic meaning requires identifiable variables, readable examples, and appropriate causal interventions.','',
    'For each of the eight existing adaptive task graphs, analyze each layer and Up/Down projection separately. The signed DEU coefficient is z_i = sigma_i v_i^T h at the final prompt token. Since the left singular vectors u_i are orthonormal, PCA of these coefficients is isometric to PCA of the selected module-output reconstruction sum_i u_i z_i. Do not concatenate distinct layers into a single feature. No SAE is trained: these are DEU-selected candidate subspaces, an adaptation of the paper.','',
    r'$$S(f)=\min_{R,k} I((Rf)_{1:k};(Rf)_{k+1:d}),\qquad M_\epsilon(f)=\max_{\|v\|=1,c}\Pr\left[|v^Tf+c|<\epsilon\sqrt{\mathbb E[(v^Tf+c)^2]}\right].$$','',
    '## Protocol and numerical limits','',
    '- Reuse the preceding experiment\'s 32 calibration and 32 held-out evaluation examples per dataset, disjoint from graph discovery. All eight datasets are pooled for geometry: 256 calibration and 256 evaluation prompts. Thus each task graph is tested on an explicitly task-mixed input distribution, not only its own dataset. This distribution can itself create mixtures.','- Fit PCA and isotropic normalization on calibration only. Evaluate PC1–2 and PC2–3 where rank permits, retaining explained variance and every per-case coordinate. These planes cannot certify the irreducibility of the full group.','- S uses the paper\'s 1,000-angle search, 40×40 histogram, clipping to [-3,3], and natural-log MI in nats. Held-out MI uses the calibration-selected angle. Histogram bias is substantial at 256 samples; a same-size covariance-matched Gaussian reference is diagnostic, not a significance test.','- M uses epsilon 0.05, 0.1 and 0.2, searching 128 directions and 65 empirical-quantile translations. This finite search is an approximation/lower bound, replacing the paper\'s 10,000-step softened gradient optimization. Held-out M freezes the calibration direction and translation; its RMS denominator is evaluated on the held-out distribution.','- Rank candidates by calibration S × (1−M_0.1), following the paper\'s exploratory cluster ranking. Select one local plane per task per module; no threshold declares a feature interpretable.','- On held-out same-dataset pairs with different correct option labels, transplant donor coefficients at the final token. Measure the change in donor-answer minus recipient-answer logit. Compare the joint PCA plane, each PCA axis, every original DEU, the full local group, an equal-dimension random plane and an identity self-patch. Pairs are reused and dependent; reported standard errors are descriptive, not hypothesis tests.','- Donor-label transfer probes answer-related causal influence, and may reflect option-label coding. It does not prove a human concept was transferred. activation_examples.json retains real prompts and coordinates for semantic inspection. Calendar-circle discovery, semantic ground-truth intervention, and NaNA interpretable-percentage claims are outside this run; no such conclusion is inferred.','- PCA axes and original DEUs differ. Stronger joint effects alone do not prove nonlinear synergy or that members are individually uninterpretable. Graph nonmembers are not automatically safe to prune.','- The requested “13B” model uses the existing Qwen3-14B checkpoint, as in the preceding experiment.','',
    '## Run status and results','']
    for name in MODELS:
        d=OUT/name; state=read(d/'status.json') if (d/'status.json').exists() else {'state':'pending'}
        lines += [f'### {name}', '',f'Status: `{state}`','']
        if not (d/'local_geometry.csv').exists(): continue
        with (d/'local_geometry.csv').open() as f: rows=list(csv.DictReader(f))
        lines += [f'Analyzed {len(rows)} local PCA planes. Raw geometry: [CSV]({name}/local_geometry.csv). Candidate evidence: [examples]({name}/activation_examples.json).','']
        fig,axes=plt.subplots(1,2,figsize=(13,4))
        for site,color in [('up_proj','tab:blue'),('down_proj','tab:orange')]:
            r=[a for a in rows if a['module']==site]
            axes[0].scatter([float(a['M0.1_test_fixed']) for a in r],[float(a['S_test_fixed']) for a in r],s=10,alpha=.4,label=site,color=color)
        axes[0].set(xlabel='Held-out near-hyperplane fraction M (epsilon = 0.1)',ylabel='Held-out MI at calibration-selected rotation (nats)',title='Local plane geometry'); axes[0].legend()
        if (d/'causal_results.json').exists():
            causal_rows=read(d/'causal_results.json'); keys=list(dict.fromkeys(a['candidate'] for a in causal_rows))
            for mode,marker in [('joint_PC_plane','o'),('PC_axis_1','^'),('PC_axis_2','v'),('random_plane','x')]:
                r=[next(a for a in causal_rows if a['candidate']==k and a['mode']==mode) for k in keys]
                axes[1].plot(range(len(keys)),[a['mean_donor_logit_shift'] for a in r],marker=marker,label=mode)
            axes[1].legend(fontsize=8); axes[1].axhline(0,color='gray',lw=.5)
            lines+=['| Candidate | Joint shift | PC1 shift | PC2 shift | Random shift |','|---|---:|---:|---:|---:|']
            for k in keys:
                values={a['mode']:a['mean_donor_logit_shift'] for a in causal_rows if a['candidate']==k}
                lines.append('| '+k+' | '+' | '.join(f'{values[m]:.4f}' for m in ['joint_PC_plane','PC_axis_1','PC_axis_2','random_plane'])+' |')
            save(d/'candidate_axis.json',dict(enumerate(keys)))
        axes[1].set(xlabel='Candidate index (zero-based; candidate_axis.json)',ylabel='Mean change in donor-minus-recipient answer logit',title='Held-out donor intervention')
        fig.suptitle(name+' — geometric evidence and causal influence')
        add_reading_guide(fig,['Left: each point is one task-graph / layer / module / PCA-plane candidate, evaluated on held-out prompts.',
          'Blue up_proj and orange down_proj identify the two MLP projection types; neither color means interpretable.',
          'Left x: larger M indicates more concentration near a hyperplane. Left y: larger MI indicates less independence at the fitted rotation.',
          'Right x: candidate IDs are listed in candidate_axis.json. Right y: positive values move logits toward the donor answer.',
          'joint_PC_plane patches two PCA axes together; PC_axis_1 and PC_axis_2 patch one fitted axis each.',
          'random_plane patches two random orthogonal directions within the same DEU group; all patches use the final prompt token.'])
        fig.savefig(d/'geometry_and_causality.png',dpi=160); plt.close(fig)
        lines+=['',f'![Geometry and causal results]({name}/geometry_and_causality.png)','']
    lines+=['## Conclusion policy','','Results support candidate geometric dependence and answer-related causal influence only. A human-interpretable multidimensional feature requires independent semantic validation. No irreducibility certification, safe-pruning conclusion, or interpretability percentage is produced from these diagnostics alone.','']
    (OUT/'report.md').write_text('\n'.join(lines))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=MODELS); p.add_argument('--report',action='store_true'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    torch.set_num_threads(8)
    if a.self_test:
        results=controls(); OUT.mkdir(parents=True,exist_ok=True); save(OUT/'synthetic_controls.json',results)
        assert results['circle']['S_cal']>results['independent_gaussian']['S_cal']
        assert results['line_mixture']['M0.1_cal']>results['circle']['M0.1_cal']
        print('Synthetic circle/Gaussian/mixture checks passed',flush=True)
    elif a.report: report()
    else: analyze(a.model)
if __name__=='__main__': main()
