"""Adaptive target-conditioned soft bounds; no previous-model initialization."""
import copy,math,time
from dataclasses import dataclass,asdict
import numpy as np
import torch
from methods.stripv15.runtime import savings_table
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_2.runtime import (Settings as BaseSettings,restore_checkpoint,nonpersistent_buffers,choice_kl,fit_inputs,output_error)
from methods.stripv14.runtime import sections
from .allocation import allocate,penalty,layer_penalties

def algorithm(bits):return f'mlp_target_softbounds_layermean_int{bits}_fixedbytes_kl_v1'
ALGORITHM=algorithm(1)
@dataclass
class Settings(BaseSettings):
    alpha:float=.25
    eta:float=1.
    solver_transfers:int=64
    def validate(self):
        super().validate()
        if not 0<self.alpha<=1 or self.eta<0 or not math.isfinite(self.eta):raise ValueError('Invalid soft-bound settings')
        if self.block!=64 or self.solver_transfers<0:raise ValueError('Use 64-neuron paired transfers')

@torch.no_grad()
def compress(model,guide,factors,statistics,teacher,settings,emit=lambda **kw:None,save_layer=None):
    settings.validate();start=time.perf_counter();device=next(model.parameters()).device
    before=sections(model);b0=before['total_bytes'];reserve=min(1048576,math.floor(.001*b0))
    target=math.floor((1-settings.savings)*b0)-reserve
    # global_prefix takes the maximum permitted whole-model saving.
    upper_saving=settings.savings+settings.tolerance
    originals=[copy.deepcopy(layer.mlp).cpu() for layer in model.model.layers]
    tables=[]
    for mlp in originals:
        saved=savings_table(mlp,64,bits=settings.bits)
        original=sum(t.numel()*t.element_size() for t in mlp.state_dict().values())
        tables.append(np.asarray([original-value+4*k for k,value in enumerate(saved)],dtype=np.int64))
    fixed=b0-sum(int(t[0]) for t in tables)
    if b0-target>sum(int(t[0]-t.min()) for t in tables):raise ValueError('MLP-only storage capacity infeasible')
    memberships,orders,allocation,curve=allocate(statistics,tables,b0,settings,emit)
    reference=allocation['reference'];widths=np.array([len(order) for order in orders])
    initial=[set(ids) for ids in memberships]
    initial_info=dict(counts=[len(ids) for ids in initial],seed_counts=allocation['seed_counts'],initial_bytes=reference['budget_bytes'],reference=reference)
    def build(i,ids):
        source=originals[i].to(device)
        try:module=MixedMLP151(source,sorted(ids),64,bits=settings.bits) if ids else copy.deepcopy(source)
        finally:source.cpu()
        return module.to(device)
    def storage(members):return fixed+sum(int(table[len(ids)]) for table,ids in zip(tables,members))
    def feasible(byte_count):return byte_count==reference['budget_bytes']
    for i,ids in enumerate(memberships):
        model.model.layers[i].mlp=build(i,ids)
        emit(event='soft_bound_allocation_layer',layer=i,selected=len(ids),intermediate=len(orders[i]))
    measured=sections(model)['total_bytes']
    if measured!=storage(memberships) or not feasible(measured):raise AssertionError('Packed tensor budget disagrees with exact tables')
    if save_layer:
        arrays=dict(reference_storage_scan=curve)
        arrays.update({f'layer_{i}_initial_indices':np.asarray(sorted(ids),dtype=np.int32) for i,ids in enumerate(initial)})
        arrays.update({f'layer_{i}_seed_indices':orders[i][:k] for i,k in enumerate(allocation['seed_counts'])})
        save_layer(-1,arrays,initial_info,[])
    emit(event='initial_student_kl');initial_kl=choice_kl(model,guide,teacher);current_kl=initial_kl
    emit(event='initial_student_kl_complete',kl=initial_kl,counts=initial_info['counts'])
    kl_scale=max(initial_kl,1e-6)
    initial_penalty=penalty([len(ids) for ids in initial],widths,reference);current_penalty=initial_penalty
    initial_regularized=initial_kl/kl_scale+settings.eta*initial_penalty;current_regularized=initial_regularized
    proposals=[];accepted=[];stop='maximum_exchanges';errors=None
    for round_index in range(settings.repair_rounds):
        for step in range(settings.accepts_per_round):
            inputs=fit_inputs(model,guide,emit);errors=[]
            for i,source in enumerate(originals):
                source.to(device)
                try:errors.append(output_error(model.model.layers[i].mlp,source,inputs[i],device))
                finally:source.cpu()
            restore_layers=sorted([i for i,ids in enumerate(memberships) if len(ids)>=settings.block],key=lambda i:(-errors[i]['mse'],i))[:settings.candidate_layers]
            next_scores={i:float(statistics[i]['score'][next(j for j in orders[i] if j not in ids)]) for i,ids in enumerate(memberships) if len(ids)<len(orders[i])}
            add_layers=sorted(next_scores,key=lambda i:(next_scores[i],i))[:settings.candidate_layers]
            screened=[];baseline_bytes=storage(memberships)
            for restore in restore_layers:
                removed=set([j for j in reversed(orders[restore]) if j in memberships[restore]][:settings.block]);restored=memberships[restore]-removed
                restore_delta=int(tables[restore][len(restored)]-tables[restore][len(memberships[restore])])
                for addition in add_layers:
                    if addition==restore:continue
                    available=[j for j in orders[addition] if j not in memberships[addition]];k=len(memberships[addition])
                    identity=dict(round=round_index,step=step,restore_layer=restore,addition_layer=addition,restored_count=len(removed))
                    count=settings.block
                    if len(available)<count:
                        proposals.append(dict(**identity,status='insufficient_addition_capacity'));continue
                    candidate_bytes=baseline_bytes+restore_delta+int(tables[addition][k+count]-tables[addition][k])
                    if not feasible(candidate_bytes):
                        proposals.append(dict(**identity,status='fixed_byte_budget_rejected'));continue
                    added=memberships[addition]|set(available[:count])
                    candidate_counts=[len(ids) for ids in memberships];candidate_counts[restore]=len(restored);candidate_counts[addition]=len(added)
                    candidate_penalty=penalty(candidate_counts,widths,reference)
                    changes={restore:build(restore,restored),addition:build(addition,added)}
                    fit_delta=0.
                    for i,module in changes.items():
                        originals[i].to(device)
                        try:fit_delta+=output_error(module,originals[i],inputs[i],device)['mse']-errors[i]['mse']
                        finally:originals[i].cpu()
                    entry=dict(**identity,added_count=count,bytes=candidate_bytes,soft_penalty=candidate_penalty,fit_mse_delta=fit_delta,status='fit_screened')
                    proposals.append(entry);screened.append((fit_delta,restore,addition,restored,added,entry))
                    del changes
            screened.sort(key=lambda item:(item[0],item[1],item[2]));best=None
            for item in screened[:settings.finalists]:
                fit_delta,restore,addition,restored,added,entry=item
                old={i:model.model.layers[i].mlp for i in (restore,addition)}
                try:
                    model.model.layers[restore].mlp=build(restore,restored);model.model.layers[addition].mlp=build(addition,added)
                    candidate_kl=choice_kl(model,guide,teacher)
                finally:
                    for i,module in old.items():model.model.layers[i].mlp=module
                candidate_regularized=candidate_kl/kl_scale+settings.eta*entry['soft_penalty']
                entry.update(status='kl_evaluated',kl=candidate_kl,kl_improvement=current_kl-candidate_kl,regularized_kl=candidate_regularized,regularized_improvement=current_regularized-candidate_regularized)
                emit(event='exchange_candidate',**entry)
                if current_kl-candidate_kl>settings.minimum_kl_improvement and current_regularized-candidate_regularized>1e-9:
                    key=(candidate_regularized,candidate_kl,fit_delta,restore,addition)
                    if best is None or key<best[0]:best=(key,item)
            if best is None:
                stop='no_feasible_improving_exchange';break
            _,item=best;_,restore,addition,restored,added,entry=item
            model.model.layers[restore].mlp=build(restore,restored);model.model.layers[addition].mlp=build(addition,added)
            memberships[restore]=restored;memberships[addition]=added;current_kl=entry['kl'];current_penalty=entry['soft_penalty'];current_regularized=entry['regularized_kl'];entry['status']='accepted';accepted.append(dict(entry))
            emit(event='exchange_accepted',accepted_exchanges=len(accepted),**entry)
            errors=None;del inputs
        if stop=='no_feasible_improving_exchange':break
    inputs=fit_inputs(model,guide,emit);errors=[];rows=[];members=[]
    for i,ids in enumerate(memberships):
        source=originals[i].to(device)
        try:diagnostic=output_error(model.model.layers[i].mlp,source,inputs[i],device)
        finally:source.cpu()
        errors.append(diagnostic)
        row=dict(layer=i,initial_lowbit_count=len(initial[i]),lowbit_count=len(ids),bf16_count=len(orders[i])-len(ids),bits=settings.bits,
                 selected_score_mass=float(statistics[i]['score'][sorted(ids)].sum()) if ids else 0.,raw_task_mass=float(statistics[i]['task'].sum()),raw_deu_mass=float(statistics[i]['deu'].sum()),bytes=int(tables[i][len(ids)]),**diagnostic)
        fraction=len(ids)/len(orders[i]);row.update(soft_lower=reference['lower'],soft_upper=reference['upper'],lowbit_fraction=fraction,below_soft_lower=max(0.,reference['lower']-fraction),above_soft_upper=max(0.,fraction-reference['upper']))
        rows.append(row);members.append(dict(layer=i,indices=sorted(ids),initial_indices=sorted(initial[i])))
        if save_layer:save_layer(i,statistics[i],row,sorted(ids))
    after=sections(model)
    if after['total_bytes']!=storage(memberships) or not feasible(after['total_bytes']):raise AssertionError('Final budget failure')
    final_kl=choice_kl(model,guide,teacher)
    if final_kl>initial_kl+1e-7 or current_regularized>initial_regularized+1e-9:raise AssertionError('KL repair objective increased')
    if abs(final_kl-current_kl)>1e-7:raise AssertionError('Committed KL mismatch')
    return dict(algorithm=algorithm(settings.bits),settings=asdict(settings),before=before,after=after,
        actual_savings=1-after['total_bytes']/b0,quality_accepted=all(row['relative_error']<=settings.mlp_max_output_error for row in rows),
        layers=rows,memberships=members,initial=initial_info,initial_kl=initial_kl,final_kl=final_kl,allocation=allocation,
        initial_soft_penalty=initial_penalty,final_soft_penalty=current_penalty,initial_regularized_kl=initial_regularized,final_regularized_kl=current_regularized,
        repair=dict(proposals=proposals,accepted=accepted,stop_reason=stop,final_is_global_prefix=False,fit_screen='Actual packed MLP error on sampled inputs from the same current student prefix'),seconds=time.perf_counter()-start)
