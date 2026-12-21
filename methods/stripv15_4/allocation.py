"""Exact target conversion and soft-penalized count redistribution on CPU."""
import math
import numpy as np

def reference_budget(tables,before,saving,tolerance=.005,alpha=.25):
    widths=np.array([len(t)-1 for t in tables],dtype=np.int64)
    if not len(widths) or not np.all(widths==widths[0]):raise ValueError('Equal MLP widths required')
    if not all(np.array_equal(t,tables[0]) for t in tables):raise ValueError('Equal MLP storage geometry required')
    fixed=int(before-sum(int(t[0]) for t in tables))
    reserve=min(1048576,math.floor(.001*before));target=math.floor((1-saving)*before)-reserve
    curve=fixed+np.stack(tables).sum(0)
    valid=np.flatnonzero((curve<=target)&(curve>=math.ceil((1-saving-tolerance)*before)))
    if not len(valid):raise ValueError('No feasible analytic reference for this target')
    best=int(max(curve[valid]));k=int(next(i for i in valid if curve[i]==best));center=k/int(widths[0])
    half=max(alpha*min(center,1-center),1/int(widths[0]))
    return dict(reference_count=k,center=center,half_width=half,lower=max(0.,center-half),upper=min(1.,center+half),
        alpha=alpha,budget_bytes=best,actual_savings=1-best/before,header_reserve_bytes=reserve,target_ceiling_bytes=target),curve

def layer_penalties(counts,widths,reference):
    counts=np.asarray(counts,dtype=np.float64);widths=np.asarray(widths,dtype=np.float64);ratio=counts/widths
    violation=(np.maximum(reference['lower']-ratio,0)/reference['half_width'])**2+(np.maximum(ratio-reference['upper'],0)/reference['half_width'])**2
    return violation*widths/widths.sum()

def penalty(counts,widths,reference):return float(layer_penalties(counts,widths,reference).sum())

def allocation_objective(counts,prefix,widths,reference,eta):
    return float(sum(prefix[i][k] for i,k in enumerate(counts)))+eta*penalty(counts,widths,reference)

def allocate(scores,tables,before,settings,emit=lambda **kw:None):
    widths=np.array([len(s['score']) for s in scores],dtype=np.int64)
    reference,curve=reference_budget(tables,before,settings.savings,settings.tolerance,settings.alpha)
    orders=[np.lexsort((np.arange(m),row['base'].numpy(),row['score'].numpy())).astype(np.int32) for row,m in zip(scores,widths)]
    prefix=[np.r_[0.,np.cumsum(row['score'].numpy()[order],dtype=np.float64)] for row,order in zip(scores,orders)]
    if not all(np.isfinite(p).all() for p in prefix):raise ValueError('Nonfinite score prefix sums')
    counts=np.full(len(scores),reference['reference_count'],dtype=np.int64);seed=counts.copy();trace=[]
    fixed=int(before-sum(int(t[0]) for t in tables))
    def storage(ks):return fixed+sum(int(t[k]) for t,k in zip(tables,ks))
    initial_objective=allocation_objective(counts,prefix,widths,reference,settings.eta);stop='maximum_transfers'
    emit(event='soft_bound_reference',**reference)
    for step in range(settings.solver_transfers):
        current=allocation_objective(counts,prefix,widths,reference,settings.eta)
        base_penalty=layer_penalties(counts,widths,reference)
        restore_cost=np.full(len(counts),np.inf);add_cost=restore_cost.copy()
        restore_bytes=np.zeros(len(counts),dtype=np.int64);add_bytes=restore_bytes.copy()
        for i,k in enumerate(counts):
            if k>=settings.block:
                kk=counts.copy();kk[i]-=settings.block
                restore_cost[i]=prefix[i][kk[i]]-prefix[i][k]+settings.eta*(layer_penalties(kk,widths,reference)[i]-base_penalty[i])
                restore_bytes[i]=tables[i][kk[i]]-tables[i][k]
            if k+settings.block<=widths[i]:
                kk=counts.copy();kk[i]+=settings.block
                add_cost[i]=prefix[i][kk[i]]-prefix[i][k]+settings.eta*(layer_penalties(kk,widths,reference)[i]-base_penalty[i])
                add_bytes[i]=tables[i][kk[i]]-tables[i][k]
        changes=restore_cost[:,None]+add_cost[None,:]
        changes[(restore_bytes[:,None]+add_bytes[None,:])!=0]=np.inf
        np.fill_diagonal(changes,np.inf)
        restore,addition=np.unravel_index(np.argmin(changes),changes.shape)
        if not np.isfinite(changes[restore,addition]) or changes[restore,addition]>=-1e-12:
            stop='no_improving_count_transfer';break
        counts[restore]-=settings.block;counts[addition]+=settings.block
        measured=allocation_objective(counts,prefix,widths,reference,settings.eta)
        if measured>=current-1e-12 or storage(counts)!=reference['budget_bytes']:raise AssertionError('Count solver invariant failed')
        entry=dict(step=step,restore_layer=int(restore),addition_layer=int(addition),objective=measured,penalty=penalty(counts,widths,reference),counts=counts.tolist(),bytes=storage(counts))
        trace.append(entry);emit(event='soft_bound_count_transfer',**entry)
    memberships=[set(map(int,order[:k])) for order,k in zip(orders,counts)]
    plan=dict(reference=reference,seed_counts=seed.tolist(),counts=counts.tolist(),initial_objective=initial_objective,
        final_objective=allocation_objective(counts,prefix,widths,reference,settings.eta),final_penalty=penalty(counts,widths,reference),transfers=trace,stop_reason=stop)
    return memberships,orders,plan,curve
