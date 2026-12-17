"""Six-module averages of recorded retention and consecutive test accuracy changes."""
import csv,json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure

RUN='stripv6_layer_pure_prompt_qwen3_4b_20261213_032133_1456122'
OUT=Path('outputs/stripv6_layer/Qwen3-4B/arcc/stripv6_layer')/RUN
LOG=Path('logs/stripv6_layer/Qwen3-4B/arcc/stripv6_layer')/RUN
KINDS=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj']
LABELS=['Q','K','V','O','Up','Down']


def main():
    rounds=json.loads((OUT/'round_details.json').read_text())
    points=json.loads((OUT/'curve_points.json').read_text())
    assert len(points)==len(rounds)+1
    values={k:[] for k in KINDS}
    for i,r in enumerate(rounds,1):
        assert r['round']==points[i]['round']==i
        assert len(r['selected_modules'])==1
        kind=r['selected_modules'][0].split('.')[-1]
        values[kind].append((float(r['selected']['retention_percent']),
                            100*(points[i]['accuracy']-points[i-1]['accuracy'])))
    rows=[]
    for k,label in zip(KINDS,LABELS):
        a=np.array(values[k])
        assert len(a)==36
        rows.append(dict(module=label,pruning_operations=len(a),
                         mean_retention_percent=float(a[:,0].mean()),
                         mean_accuracy_change_pp=float(a[:,1].mean())))
    assert np.isclose(sum(r['mean_accuracy_change_pp']*r['pruning_operations'] for r in rows),
                      100*(points[-1]['accuracy']-points[0]['accuracy']))
    with (OUT/'module_mean_retention_accuracy.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for key,filename,ylabel,title,fmt in [
        ('mean_retention_percent','module_mean_retention.png','Mean SVD component retention (%)',
         'Average retention selected for each projection type','%.2f%%'),
        ('mean_accuracy_change_pp','module_mean_accuracy_change.png','Mean accuracy change per pruning operation (pp)',
         'Average full-test accuracy change after pruning each projection type','%+.4f')]:
        y=[r[key] for r in rows]
        fig=Figure(figsize=(10,6));ax=fig.subplots()
        colors=['#2878B5']*6 if key=='mean_retention_percent' else ['#329166' if v>=0 else '#CB4C4C' for v in y]
        bars=ax.bar(LABELS,y,color=colors,width=.62)
        ax.bar_label(bars,fmt=fmt,padding=5,fontsize=11)
        ax.set(xlabel='Projection type',ylabel=ylabel,title='Qwen3-4B | ARCC | '+title)
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        if key=='mean_retention_percent':
            ax.set_ylim(0,100)
        else:
            ax.axhline(0,color='#334155',lw=.8);ax.margins(y=.25)
        note=('Arithmetic mean over 36 selected projection retention rates per type; logged percentages before integer-rank rounding.'
              if key=='mean_retention_percent' else
              'Mean of accuracy(after) − accuracy(before) over 36 operations per type, on the same 1,172 test examples.\nChanges are measured along the cumulative pruning trajectory; they are not isolated module ablations.')
        fig.text(.08,.02,note,fontsize=9,color='#42556A')
        fig.tight_layout(rect=(0,.09,1,.97))
        fig.savefig(LOG/filename,dpi=180)
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
