"""Uniform common-progress MLP/QK/VO compression with shared-pass refresh."""
import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from methods.stripv14.runtime import sections
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv15_2.runtime import choice_kl, fit_inputs, output_error
from .allocation import make_tables, select_increment
from .lowbit import FORMAT, FAMILIES, PROJECTIONS, install_attention, restore_checkpoint, nonpersistent_buffers
from .scoring import rescore

ALGORITHM = 'v16_currentstate_mlp_qkvo_binary_shared_pass_uniform_v1'


def algorithm(bits=1):
    if bits != 1:
        raise ValueError('V16 uses symmetric binary weights')
    return ALGORITHM


@dataclass
class Settings:
    savings: float
    bits: int = 1
    group_size: int = 64
    rounds: int = 32
    tolerance: float = .005
    mlp_max_output_error: float = .05
    score_batch: int = 8

    def validate(self):
        if not 0 < self.savings < 1 or self.bits != 1 or self.group_size != 64:
            raise ValueError('Invalid V16 precision or budget')
        if self.rounds < 1 or self.score_batch < 1 or not 0 < self.tolerance < 1:
            raise ValueError('Invalid V16 schedule')


def membership_hash(memberships):
    value = [{family: sorted(row[family]) for family in FAMILIES} for row in memberships]
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def read_memberships(model):
    return [dict(mlp=set(getattr(layer.mlp, 'selected_indices', torch.empty(0, dtype=torch.int32)).tolist()),
                 qk=set(getattr(layer.self_attn, 'v16_qk_indices', torch.empty(0, dtype=torch.int32)).tolist()),
                 vo=set(getattr(layer.self_attn, 'v16_vo_indices', torch.empty(0, dtype=torch.int32)).tolist()))
            for layer in model.model.layers]


@torch.no_grad()
def compress(model, guide, factors, teacher, settings, emit=lambda **kw: None, save_scores=None,
             save_round=None, save_layer=None, resume_checkpoint=None, expected_fingerprints=None):
    settings.validate(); start = time.perf_counter()
    device = next(model.parameters()).device
    before = sections(model); b0 = before['total_bytes']
    originals = [dict(mlp=copy.deepcopy(layer.mlp).cpu(),
                      attention={name: copy.deepcopy(getattr(layer.self_attn, name)).cpu() for name in PROJECTIONS})
                 for layer in model.model.layers]
    tables = make_tables(originals, model.config, b0)
    masks = [{family: set() for family in FAMILIES} for _ in originals]
    history = []; completed = 0; progress_index = 0
    initial_kl = choice_kl(model, guide, teacher)
    if resume_checkpoint is not None and Path(resume_checkpoint).exists():
        saved = torch.load(resume_checkpoint, map_location='cpu', weights_only=True)
        state = saved['v16_state']
        if state['settings'] != asdict(settings) or state['before'] != before:
            raise ValueError('V16 round-resume configuration changed')
        if expected_fingerprints is not None and saved['source_fingerprints'] != expected_fingerprints:
            raise ValueError('V16 round-resume source fingerprints changed')
        restored = restore_checkpoint(resume_checkpoint, device)
        for current, previous in zip(model.model.layers, restored.model.layers):
            current.mlp = previous.mlp
            for name in PROJECTIONS:
                setattr(current.self_attn, name, getattr(previous.self_attn, name))
            for family in ('qk', 'vo'):
                key = 'v16_' + family + '_indices'
                value = previous.self_attn._buffers.get(key)
                if value is not None:
                    current.self_attn.register_buffer(key, value)
        masks = read_memberships(model)
        history = state['history']; completed = state['completed_round']
        progress_index = state['progress_index']; initial_kl = state['initial_kl']
        if history and membership_hash(masks) != history[-1]['state_after']:
            raise ValueError('V16 round mask hash changed')
        del saved, restored
        emit(event='resume_current_student', completed_round=completed)
    for number in range(completed + 1, settings.rounds + 1):
        scheduled = settings.savings * number / settings.rounds
        state_before = membership_hash(masks)
        emit(event='recompute_shared_importance', round=number, rounds=settings.rounds,
             scheduled_saving=scheduled, state=state_before)
        scores, metadata = rescore(model, originals, guide, factors, emit, score_batch=settings.score_batch)
        metadata.update(round=number, state=state_before, scheduled_saving=scheduled)
        chosen, selection, rankings = select_increment(scores, masks, tables, b0, scheduled,
                                                       progress_index, settings.tolerance)
        if save_scores:
            save_scores(number, scores, metadata, dict(rankings, uniform_storage_scan=tables['curve'],
                                                       uniform_count_scan=tables['counts']))
        for i, (old, new) in enumerate(zip(masks, chosen)):
            layer = model.model.layers[i]
            if any(not old[family].issubset(new[family]) for family in FAMILIES):
                raise AssertionError('V16 selected masks are not nested')
            if old['mlp'] != new['mlp']:
                source = originals[i]['mlp'].to(device)
                try:
                    layer.mlp = MixedMLP151(source, sorted(new['mlp']), bits=1)
                finally:
                    source.cpu()
            if old['qk'] != new['qk'] or old['vo'] != new['vo']:
                install_attention(layer.self_attn, originals[i]['attention'], new['qk'], new['vo'], model.config)
        masks = chosen; progress_index = selection['progress_index']
        actual = sections(model)['total_bytes']
        if actual != selection['bytes']:
            raise AssertionError(f'V16 packed byte scan mismatch: actual={actual}, predicted={selection["bytes"]}')
        kl = choice_kl(model, guide, teacher)
        record = dict(round=number, scheduled_saving=scheduled, actual_saving=1 - actual / b0,
                      bytes=actual, uniform_counts=selection['counts'], theta=selection['theta'],
                      progress_index=progress_index, state_before=state_before, state_after=membership_hash(masks),
                      teacher_choice_kl=kl, current_fit_gold_margin=metadata['mean_gold_margin'],
                      model_forward_calls=metadata['model_forward_calls'], model_backward_calls=metadata['model_backward_calls'],
                      gradient_sha256=metadata['gradient_sha256'], normalization=metadata['normalization'])
        history.append(record)
        if save_round:
            save_round(number, model, record, dict(settings=asdict(settings), before=before, initial_kl=initial_kl,
                       completed_round=number, progress_index=progress_index, history=history))
        emit(event='quantization_round_committed', **record)
        del scores, metadata, rankings
    # This final diagnostic pass is the same MLP-only fit-input pass as V15.5.
    inputs = fit_inputs(model, guide, emit); rows = []; memberships = []
    for i, selected in enumerate(masks):
        source = originals[i]['mlp'].to(device)
        try:
            error = output_error(model.model.layers[i].mlp, source, inputs[i], device)
        finally:
            source.cpu()
        row = dict(layer=i, lowbit_count=len(selected['mlp']), bf16_count=model.config.intermediate_size-len(selected['mlp']),
                   qk_count=len(selected['qk']), vo_count=len(selected['vo']),
                   attention_coordinate_width=model.config.num_key_value_heads * model.config.head_dim,
                   initial_lowbit_count=0, bits=1, **error)
        rows.append(row)
        memberships.append(dict(layer=i, **{family: sorted(selected[family]) for family in FAMILIES}))
        if save_layer:
            save_layer(i, row, memberships[-1])
    after = sections(model); saving = 1 - after['total_bytes'] / b0
    if not settings.savings <= saving <= settings.savings + settings.tolerance:
        raise AssertionError('V16 final byte budget missed')
    final_kl = choice_kl(model, guide, teacher)
    if abs(final_kl - history[-1]['teacher_choice_kl']) > 1e-7:
        raise AssertionError('V16 final KL disagrees with committed state')
    return dict(algorithm=ALGORITHM, quantization_format=FORMAT, settings=asdict(settings),
                before=before, after=after, actual_savings=saving, initial_kl=initial_kl, final_kl=final_kl,
                quality_accepted=all(row['relative_error'] <= settings.mlp_max_output_error for row in rows),
                quality_diagnostic_scope='MLP relative output error only; no additional Attention diagnostic forward',
                layers=rows, memberships=memberships, rounds=history, importance_refreshes=len(history),
                extra_attention_model_passes=0, soft_bounds=False, seconds=time.perf_counter()-start)
