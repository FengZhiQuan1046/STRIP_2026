"""Uniform common-progress counts at nominal/effective average-bit targets."""
import math
from fractions import Fraction
import numpy as np
from .lowbit import geometry,FAMILIES


def matrix_bytes(rows,cols,bits):
    return rows*math.ceil(cols/64)*(64*bits//8+4) if rows and cols else 0


def projection_bytes(rows,cols,selected,axis):
    if axis==0:
        return matrix_bytes(selected,cols,1)+matrix_bytes(rows-selected,cols,4)+(rows*4 if selected else 0)
    return matrix_bytes(rows,selected,1)+matrix_bytes(rows,cols-selected,4)+(cols*4 if selected else 0)


def make_tables(originals,config,before,parameters):
    geo=geometry(config);m,n,h,q,r=[geo[k] for k in ('mlp','kvwidth','hidden','qwidth','repeat')]
    mlp=np.asarray([2*matrix_bytes(k,h,1)+2*matrix_bytes(m-k,h,4)+matrix_bytes(h,k,1)+matrix_bytes(h,m-k,4)+4*k for k in range(m+1)],dtype=np.int64)
    qk=np.asarray([projection_bytes(q,h,r*k,0)+projection_bytes(n,h,k,0)+4*k for k in range(n+1)],dtype=np.int64)
    vo=np.asarray([projection_bytes(n,h,k,0)+projection_bytes(h,q,r*k,1)+4*k for k in range(n+1)],dtype=np.int64)
    layers=len(originals);eligible=layers*(3*h*m+2*(r+1)*h*n)
    fixed=before-eligible*2
    fractions=sorted({Fraction(k,width) for width in (m,n) for k in range(width+1)})
    counts=np.asarray([[f.numerator*width//f.denominator for width in (m,n,n)] for f in fractions],dtype=np.int32)
    selected=layers*(3*h*counts[:,0].astype(np.int64)+(r+1)*h*(counts[:,1].astype(np.int64)+counts[:,2]))
    curve=fixed+layers*(mlp[counts[:,0]]+qk[counts[:,1]]+vo[counts[:,2]])
    return dict(layers=[dict(mlp=mlp,qk=qk,vo=vo) for _ in originals],counts=counts,curve=curve,
                fractions=[(f.numerator,f.denominator) for f in fractions],eligible=eligible,parameters=parameters,
                binary_weights=selected,nominal_bits=4-3*selected/eligible,effective_bits=8*curve/parameters,
                fixed_bytes=fixed)


def select_increment(scores,masks,tables,target,previous_index=0,mode='nominal_quantized',tolerance=.01,before=None):
    if mode not in ('nominal_quantized','effective_model'):raise ValueError('Unknown precision budget mode')
    curve=tables['nominal_bits' if mode=='nominal_quantized' else 'effective_bits']
    reserve=0
    if mode=='effective_model':
        reserve=min(1048576,math.floor(.001*before))
    ceiling=target-8*reserve/tables['parameters'] if mode=='effective_model' else target
    feasible=np.flatnonzero((np.arange(len(curve))>=previous_index)&(curve<=ceiling+1e-12)&(curve>=max(1.,target-tolerance)-1e-12))
    if not len(feasible):raise ValueError(f'No feasible nested {mode} allocation at target {target}')
    index=int(feasible[0]);counts=tables['counts'][index];result=[];rankings={}
    for i,row in enumerate(scores):
        selected={}
        for j,family in enumerate(FAMILIES):
            old=masks[i][family];values=row[family]['score'].cpu().numpy()
            eligible=np.asarray([k for k in range(len(values)) if k not in old],dtype=np.int32)
            order=eligible[np.lexsort((eligible,values[eligible]))]
            needed=int(counts[j])-len(old)
            if needed<0:raise AssertionError('V17 mask would shrink')
            selected[family]=old|set(map(int,order[:needed]))
            if len(selected[family])!=int(counts[j]):raise AssertionError('V17 wrong candidate count')
            rankings[f'layer_{i}_{family}_remaining_order']=order
        result.append(selected)
    record=dict(progress_index=index,theta=tables['fractions'][index],counts=dict(zip(FAMILIES,map(int,counts))),
                bytes=int(tables['curve'][index]),nominal_avg_bits=float(tables['nominal_bits'][index]),
                effective_model_bits=float(tables['effective_bits'][index]),binary_weight_fraction=float(tables['binary_weights'][index]/tables['eligible']),
                binary_weights=int(tables['binary_weights'][index]),budget_mode=mode,target_avg_bits=target)
    return result,record,rankings
