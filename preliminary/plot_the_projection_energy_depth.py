#!/usr/bin/env python3
"""Plot the-token DEU projection energy across layers from existing exact CSVs."""
import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from analyze_format_token_attention import ROOT, MODELS, finish, plt, save

SOURCE = ROOT/'preliminary/results/20261210_005139_input_token_peak_depth_v1'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'preliminary/results'/
        (datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')+'_the_projection_energy_depth_v1'))
    args=parser.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(SOURCE/'per_layer_token_energy.csv',keep_default_na=False)
    data=data[data.display_token.eq('[SP]the')].copy().sort_values(['model','module','layer'])
    assert len(data)==224 and set(data.token_id)=={279} and set(data['count'])=={5}
    assert np.allclose(data.vocabulary_enrichment,data.own_head5_energy/data.vocabulary_head5_energy,atol=1e-9)
    data['energy_change_from_previous_layer']=data.groupby(['model','module']).own_head5_energy.diff()
    data['all_input_enrichment']=data.all_head5_energy/data.vocabulary_head5_energy
    data['all_input_energy_change_from_previous_layer']=data.groupby(['model','module']).all_head5_energy.diff()
    data.to_csv(out/'the_energy_by_layer.csv',index=False)
    summary=pd.read_csv(SOURCE/'depth_summary.csv',keep_default_na=False)
    summary=summary[summary.token.eq('[SP]the')]
    summary.to_csv(out/'depth_summary.csv',index=False)
    common=[
        'Columns are Qwen3-4B/8B/14B. Top row = Up detector directions; bottom row = Down effector directions. X is layer index (0 = first); every layer is shown without smoothing.',
        'The token is ID 279, decoded as a leading space followed by the ([SP]the). Its unit INPUT EMBEDDING vector is projected onto the top 5% of DEUs in each layer.',
        'Each layer independently ranks |native first-order contribution| / sigma for the same fixed ARC input. Projection energies do not multiply by singular values.',
        'The prompt contains five occurrences of this ID. They share the SAME static embedding, so this measurement is identical for all five; it is not a contextual per-position energy or attention weight.',
        'No occurrence-count multiplier is applied. Layer-specific directions and ranks change, so this does not trace an unchanged DEU through the network. Cached exact projection measurements are reused.']
    for mode,filename in [('energy','the_energy_by_layer.png'),('enrichment','the_enrichment_by_layer.png'),('change','the_energy_change_by_layer.png')]:
        fig,axes=plt.subplots(2,3,figsize=(18,8),sharey=True)
        for col,name in enumerate(MODELS):
            for row,site in enumerate(['up_proj','down_proj']):
                axis=axes[row,col]; d=data[data.model.eq(name)&data.module.eq(site)]
                assert len(d)==(40 if name=='Qwen3-14B' else 36)
                if mode=='energy':
                    axis.plot(d.layer,d.own_head5_energy*100,'.-',color='tab:orange',label='the: unit-token projection energy')
                    axis.plot(d.layer,d.all_head5_energy*100,color='tab:blue',ls='--',label='All input tokens: mean energy')
                    axis.plot(d.layer,d.vocabulary_head5_energy*100,'k--',label='Whole-vocabulary reference')
                    axis.axhline(5,color='gray',ls=':',label='Approx. equal-energy reference: 5%')
                    ylabel='Energy in highest-ranked 5% of DEUs (%)'
                    axis.set_ylim(bottom=0)
                elif mode=='enrichment':
                    axis.plot(d.layer,d.vocabulary_enrichment,'.-',color='tab:orange',label='the energy / vocabulary energy')
                    axis.plot(d.layer,d.all_input_enrichment,color='tab:blue',ls='--',label='All input tokens / vocabulary')
                    axis.axhline(1,color='gray',ls=':',label='Same concentration as vocabulary: 1')
                    ylabel='Token energy / whole-vocabulary energy'
                    axis.set_ylim(bottom=0)
                else:
                    axis.plot(d.layer,d.energy_change_from_previous_layer*100,'.-',color='tab:orange',label='the: energy change from previous layer')
                    axis.plot(d.layer,d.all_input_energy_change_from_previous_layer*100,color='tab:blue',ls='--',label='All input tokens: change from previous layer')
                    axis.axhline(0,color='gray',ls=':',label='No change from previous layer')
                    ylabel='Energy change (percentage points)'
                last=int(d.layer.max())
                axis.set(title=f'{name} | {site}',xlabel='Layer index (0 = first layer)',ylabel=ylabel,xlim=(0,last))
                axis.set_xticks(sorted(set(range(0,last+1,5))|{last}))
                axis.legend(fontsize=8); axis.grid(alpha=.2)
        if mode=='energy':
            upper=max(data.own_head5_energy.max(),data.all_head5_energy.max(),data.vocabulary_head5_energy.max(),.05)*108
            for axis in axes.ravel(): axis.set_ylim(0,upper)
        elif mode=='enrichment':
            upper=max(data.vocabulary_enrichment.max(),data.all_input_enrichment.max(),1)*1.08
            for axis in axes.ravel(): axis.set_ylim(0,upper)
        else:
            bound=max(data.energy_change_from_previous_layer.abs().max(),data.all_input_energy_change_from_previous_layer.abs().max())*108
            for axis in axes.ravel(): axis.set_ylim(-bound,bound)
        if mode=='energy':
            extra='Orange = the-token energy. Blue dashed = average over all 37 input token positions, including repetitions, on the same top-5% DEUs. Black dashed = vocabulary reference; gray 5% is approximate.'
            title='How the DEU projection energy of the token the changes across model layers'
        elif mode=='enrichment':
            extra='Orange = the-token energy / vocabulary energy. Blue dashed = all-input mean energy / vocabulary energy on the same directions. Values above 1 indicate greater concentration than vocabulary.'
            title='The-token projection energy across layers, relative to the vocabulary reference'
        else:
            extra='Orange = the-token energy change; blue dashed = all-input mean energy change. Both subtract the previous layer in percentage points; layer 0 is missing. Positive means greater concentration, not a causal layer effect.'
            title='Adjacent-layer changes in the DEU projection energy of the token the'
        finish(fig,out/filename,common+[extra],title=title)
    rows=['# The-token DEU projection energy across model layers','',
          'This preliminary analysis uses the original static token-projection energy definition, not the later attention-probability experiment. All values are read from the completed exact per-layer token-energy CSV. No model inference, training, or GPU computation is required.','',
          '![The-token energy](the_energy_by_layer.png)','',
          '![Adjacent-layer energy change](the_energy_change_by_layer.png)','',
          '![Vocabulary-relative energy](the_enrichment_by_layer.png)','',
          r'For layer $\ell$ and its top-5% DEU set $B_\ell$, $E_{\ell}(\mathrm{the})=\sum_{i\in B_\ell}(\hat e_{\mathrm{the}}^Tq_{\ell i})^2$. Up uses right singular directions and Down uses left singular directions. Directions are ranked independently per layer by the sigma-neutral native-gradient score.','',
          'The input is the fixed ARC brain-protection prompt. ID 279 is decoded as a leading space plus the and appears at positions 4, 12, 19, 25 and 31. These occurrences have the same static embedding and therefore the same energy under this definition. They are not five contextualized energy traces. The projection energy excludes occurrence-frequency weighting and is distinct from attention weights and output-message norm shares.','',
          'Every figure includes the all-input-token reference as a blue dashed line. It uniformly averages all 37 valid input positions, retaining repeated token occurrences, on the same ranked directions. The enrichment and adjacent-layer-change figures apply their transformations to both the-token and all-input curves.','',
          '| Model | Module | First layer | Final layer | Maximum | Peak layer |',
          '|---|---|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        rows.append(f'| {r.model} | {r.module} | {r.first_layer_energy:.2%} | {r.last_layer_energy:.2%} | {r.maximum_energy:.2%} | {int(r.peak_layer)} |')
    rows+=['','All plots have English axes, legends and footer explanations. Every layer is shown without smoothing. Differences across layers describe alignment with independently ranked layer-specific bases, not causal information transfer.','',
           '[Per-layer raw values](the_energy_by_layer.csv), [summary](depth_summary.csv). Source: `'+str(SOURCE.relative_to(ROOT))+'/per_layer_token_energy.csv`.']
    (out/'report.md').write_text('\n'.join(rows)+'\n')
    save(out/'status.json',dict(state='complete',models=MODELS,layer_module_rows=len(data),token_id=279,measurement='static unit-token DEU projection energy'))
    (out/'report_complete').touch()
    (ROOT/'preliminary/the_projection_energy_latest.txt').write_text(str(out)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    main()
