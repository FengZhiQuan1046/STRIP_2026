"""Plot recorded per-round retention and full-split accuracy changes."""
import argparse,csv,json,re
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure

KINDS=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj']
COLORS=['#2878B5','#E1812C','#3B923A','#B63B3B','#8556A3','#7B6054']


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--run',default='stripv6_layer_pure_prompt_qwen3_4b_20261213_032133_1456122')
 args=p.parse_args()
 out=Path('outputs/stripv6_layer/Qwen3-4B/arcc/stripv6_layer')/args.run
 logs=Path('logs/stripv6_layer/Qwen3-4B/arcc/stripv6_layer')/args.run
 rounds=json.loads((out/'round_details.json').read_text())
 points=json.loads((out/'curve_points.json').read_text())
 assert len(points)==len(rounds)+1
 assert all(p['samples']==1172 for p in points)
 states={k:np.full(36,100.) for k in KINDS}
 selected={k:[] for k in KINDS}
 series={k:[100.] for k in KINDS}
 rows=[]
 for i,r in enumerate(rounds,1):
  assert r['round']==i and points[i]['round']==i
  assert len(r['selected_modules'])==1
  name=r['selected_modules'][0];kind=name.split('.')[-1]
  layer=int(re.search(r'layers\.(\d+)',name)[1])
  rate=float(r['selected']['retention_percent'])
  states[kind][layer]=rate
  selected[kind].append((i,rate))
  row=dict(round=i,layer=layer,projection=kind,selected_retention_percent=rate,
           accuracy_percent=100*points[i]['accuracy'],
           accuracy_change_pp=100*(points[i]['accuracy']-points[i-1]['accuracy']),
           mean_change_to_date_pp=100*(points[i]['accuracy']-points[0]['accuracy'])/i)
  for k in KINDS:
   value=states[k].mean()
   series[k].append(value);row[k+'_mean_retention_percent']=value
  rows.append(row)
 with (out/'round_retention_accuracy_changes.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 fig=Figure(figsize=(14,9));top,bottom=fig.subplots(2,1)
 for kind,color in zip(KINDS,COLORS):
  x,y=zip(*selected[kind])
  top.plot(x,y,'o-',markersize=3,lw=1,color=color,label=kind.removesuffix('_proj').upper())
  bottom.plot(range(len(points)),series[kind],lw=1.7,color=color,label=kind.removesuffix('_proj').upper())
 top.set(title='Selected projection retention at each pruning operation',ylabel='Recorded SVD component retention (%)')
 bottom.set(title='Cumulative mean retention across 36 layers per projection type',
            xlabel='Pruning round (one projection per round)',ylabel='Mean SVD component retention (%)')
 for ax in (top,bottom):
  ax.set_ylim(0,105);ax.grid(alpha=.2);ax.legend(ncol=6,fontsize=9,loc='lower left')
 fig.suptitle('STRIPv6 layer | Qwen3-4B | ARCC | Q / K / V / O / Up / Down',weight='bold',fontsize=15)
 fig.text(.06,.018,'Top: each point is the selected rate for the matrix pruned at that round; lines connect operations of the same type.\nBottom: unvisited matrices count as 100%. Values use logged retention_percent, before integer-rank rounding.',fontsize=10)
 fig.tight_layout(rect=(0,.075,1,.95))
 fig.savefig(logs/'projection_retention_by_round.png',dpi=180)
 delta=np.array([r['accuracy_change_pp'] for r in rows])
 mean=delta.mean()
 fig=Figure(figsize=(14,6));ax=fig.subplots()
 ax.bar(range(1,len(rows)+1),delta,color=np.where(delta>=0,'#329166','#CB4C4C'),width=.9,label='Change from previous round')
 ax.plot(range(1,len(rows)+1),[r['mean_change_to_date_pp'] for r in rows],color='#2878B5',lw=2,label='Mean change per round up to this round')
 ax.axhline(0,color='#334155',lw=.8)
 ax.axhline(mean,color='#8C4E9E',ls='--',label=f'Mean across all {len(rows)} rounds: {mean:+.4f} pp/round')
 ax.set(xlabel='Pruning round (one projection per round)',ylabel='Accuracy change (percentage points)',
        title='STRIPv6 layer | Qwen3-4B | ARCC | Full-test accuracy changes')
 ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
 up=int((delta>0).sum());down=int((delta<0).sum());same=int((delta==0).sum())
 fig.text(.06,.018,f'All points use the same 1,172 test examples. Positive means accuracy increased; negative means it decreased.\nBaseline {100*points[0]["accuracy"]:.2f}% → final {100*points[-1]["accuracy"]:.2f}%. Rounds: {up} increases, {down} decreases, {same} unchanged.',fontsize=10)
 fig.tight_layout(rect=(0,.09,1,.98))
 fig.savefig(logs/'accuracy_change_by_round.png',dpi=180)
 print(json.dumps(dict(rounds=len(rows),baseline_percent=100*points[0]['accuracy'],final_percent=100*points[-1]['accuracy'],mean_change_pp=mean,increases=up,decreases=down,unchanged=same,figures=str(logs)),indent=2))

if __name__=='__main__':main()
