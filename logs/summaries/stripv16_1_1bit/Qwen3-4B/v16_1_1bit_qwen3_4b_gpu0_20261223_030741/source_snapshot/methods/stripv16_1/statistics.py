"""Capture MLP and Attention in exactly the existing V15.5 model passes."""
import hashlib
from pathlib import Path

import torch

from methods.stripv15_1.deu import likelihood
from methods.stripv15_2.scoring import groups
from methods.stripv15_5.scoring import original_targets


def _cpu(value):
    return value.detach().to('cpu', copy=True).contiguous()


@torch.no_grad()
def decompose(model, directory, rank=128, seed=0, emit=lambda **kw: None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    result = []
    for i, layer in enumerate(model.model.layers):
        row = {}
        for family, module in [('mlp', layer.mlp.down_proj), ('attn', layer.self_attn.o_proj)]:
            path = directory / f'{family}_layer_{i}.pt'
            row[family] = path
            if path.exists():
                continue
            emit(event='svd_layer', layer=i, family=family, rank=rank)
            weight = module.weight.float(); k = min(rank, min(weight.shape)); q = min(k + 16, min(weight.shape))
            with torch.random.fork_rng(devices=[weight.device.index] if weight.is_cuda else []):
                torch.manual_seed(seed); u, s, v = torch.svd_lowrank(weight, q=q, niter=2)
            u, s, v = u[:, :k], s[:k], v[:, :k]
            residual = float(((weight.square().sum() - s.square().sum()).clamp_min(0) / weight.square().sum()).sqrt())
            torch.save(dict(u=u.cpu(), s=s.cpu(), v=v.cpu(), relative_residual=residual,
                            rank=k, oversampling=q-k, seed=seed, power_iterations=2), path)
        result.append(row)
    return result


def current_statistics(model, guide, factors, emit=lambda **kw: None):
    calls = dict(forward=0, backward=0)
    def count(module, args):
        calls['forward'] += 1
    root_handle = model.model.register_forward_pre_hook(count)
    try:
        return _measure(model, guide, factors, emit, calls)
    finally:
        root_handle.remove()


def _measure(model, guide, factors, emit, calls):
    from methods.stripv15_5.autograd import packed_input_gradients
    device = next(model.parameters()).device
    model.requires_grad_(False)
    observed = []
    with torch.no_grad():
        for j, (ids, labels, _) in enumerate(guide.records[:guide.fit_count]):
            observed.append(float(likelihood(model, ids.to(device), labels.to(device))))
            if j % 64 == 0:
                emit(event='current_student_likelihood', options_done=j, options_total=guide.fit_count)
    coefficients = {}; losses = []; fit_groups = groups(guide)
    for indices in fit_groups:
        gold = [j for j in indices if guide.records[j][2]]
        if len(gold) != 1:
            raise ValueError('One correct option per fit question required')
        others = [j for j in indices if j != gold[0]]
        values = torch.tensor([observed[j] for j in others], dtype=torch.float32)
        coefficients[gold[0]] = 1.
        coefficients.update({j: -float(p) for j, p in zip(others, values.softmax(0))})
        losses.append(float(observed[gold[0]] - values.logsumexp(0)))
    fs = [{family: {key: value.to(device) for key, value in torch.load(path, weights_only=True).items()
                    if key in ('u', 's', 'v')} for family, path in row.items()} for row in factors]
    inputs = [[] for _ in factors]; gradients = [[] for _ in factors]
    records = [[] for _ in factors]
    relevance = [{family: torch.zeros(len(f[family]['s']), device=device) for family in ('mlp', 'attn')} for f in fs]
    state = {}; gated = {}; handles = []; ropes = {}
    projected = {}; local_values = [dict(gate=[], up=[], z=[]) for _ in factors]

    def mlp_before(i):
        def hook(module, args):
            inputs[i].append(_cpu(args[0][0, state['positions']]))
        return hook

    def gated_before(i, indices, width):
        def hook(module, args):
            z = args[0][0, state['positions']].detach().float()
            if indices is None:
                gated[i] = z
            else:
                if i not in gated:
                    gated[i] = torch.empty((len(state['positions']), width), device=device)
                gated[i][:, indices] = z
        return hook

    def projection_after(i, key, indices, width):
        def hook(module, args, output):
            value = output[0, state['positions']].detach()
            slot = (i, key)
            if indices is None:
                projected[slot] = value
            else:
                if slot not in projected:
                    projected[slot] = value.new_empty((len(state['positions']), width))
                projected[slot][:, indices] = value
        return hook

    def mlp_after(i):
        def hook(module, args, output):
            def backward(gradient):
                g = gradient[0, state['positions']].detach().float()
                z = gated.pop(i); f = fs[i]['mlp']
                local_values[i]['z'].append(_cpu(z))
                for key in ('gate', 'up'):
                    local_values[i][key].append(_cpu(projected.pop((i, key))))
                relevance[i]['mlp'].add_((((z @ f['v']) * f['s']) * (g @ f['u'])).abs().sum(0))
                gradients[i].append(_cpu(g))
            output.register_hook(backward)
        return hook

    def attn_before(i):
        def hook(module, args, kwargs):
            if module.sliding_window is not None:
                raise ValueError('V16 currently requires full causal attention')
            p = state['position']; end = p + 1; j = state['j']
            embedding = kwargs.get('position_embeddings', args[1] if len(args) > 1 else None)
            if embedding is None:
                raise ValueError('Native RoPE position embeddings were not supplied')
            if j not in ropes:
                ropes[j] = tuple(_cpu(value[0, :end]) for value in embedding)
            mask = kwargs.get('attention_mask')
            if mask is None:
                bias = torch.zeros(end, dtype=torch.float32)
            else:
                if mask.ndim != 4:
                    raise ValueError('Unsupported native attention-mask layout')
                bias = _cpu(mask[0, 0, p, :end])
                if bias.dtype == torch.bool:
                    bias = torch.where(bias, 0., -torch.inf)
            hidden = args[0] if args else kwargs['hidden_states']
            records[i].append(dict(x=_cpu(hidden[0, :end]), cos=ropes[j][0], sin=ropes[j][1], bias=bias))
        return hook

    def norm_before(i, name):
        def hook(module, args):
            value = args[0][0]
            records[i][-1][name] = _cpu(value[state['position']] if name == 'qr' else value[:state['position'] + 1])
        return hook

    def norm_after(i, name):
        def hook(module, args, output):
            value = output[0]
            records[i][-1][name] = _cpu(value[state['position']] if name == 'qn' else value[:state['position'] + 1])
        return hook

    def value_after(i):
        def hook(module, args, output):
            cfg = model.config
            records[i][-1]['v'] = _cpu(output[0, :state['position'] + 1].reshape(-1, cfg.num_key_value_heads, cfg.head_dim))
        return hook

    def output_before(i):
        def hook(module, args):
            records[i][-1]['z'] = _cpu(args[0][0, state['position']])
        return hook

    def attn_after(i):
        def hook(module, args, output):
            record = records[i][-1]
            y = output[0] if isinstance(output, tuple) else output
            p = state['position']
            def backward(gradient):
                g = gradient[0, p].detach().float()
                record['g'] = _cpu(g)
                z = record['z'].to(device).float(); f = fs[i]['attn']
                relevance[i]['attn'].add_((((z @ f['v']) * f['s']) * (g @ f['u'])).abs())
            y.register_hook(backward)
        return hook

    try:
        handles.append(model.model.embed_tokens.register_forward_hook(lambda module, args, output: output.requires_grad_(True)))
        for i, layer in enumerate(model.model.layers):
            mlp = layer.mlp; attention = layer.self_attn
            handles.extend([mlp.register_forward_pre_hook(mlp_before(i)), mlp.register_forward_hook(mlp_after(i)),
                            attention.register_forward_pre_hook(attn_before(i), with_kwargs=True),
                            attention.register_forward_hook(attn_after(i)),
                            attention.q_norm.register_forward_pre_hook(norm_before(i, 'qr')),
                            attention.q_norm.register_forward_hook(norm_after(i, 'qn')),
                            attention.k_norm.register_forward_pre_hook(norm_before(i, 'kr')),
                            attention.k_norm.register_forward_hook(norm_after(i, 'kn')),
                            attention.v_proj.register_forward_hook(value_after(i)),
                            attention.o_proj.register_forward_pre_hook(output_before(i))])
            if hasattr(mlp, 'down_proj'):
                for key in ('gate', 'up'):
                    handles.append(getattr(mlp, key + '_proj').register_forward_hook(projection_after(i, key, None, mlp.up_proj.out_features)))
                handles.append(mlp.down_proj.register_forward_pre_hook(gated_before(i, None, mlp.up_proj.out_features)))
            else:
                selected = mlp.selected_indices.long(); width = mlp.intermediate_size
                high = torch.ones(width, device=device, dtype=torch.bool); high[selected] = False
                for key in ('gate', 'up'):
                    for prefix, indices in [('bf16', high.nonzero().flatten()), ('int2', selected)]:
                        projection = getattr(mlp, prefix + '_' + key)
                        if projection is not None:
                            handles.append(projection.register_forward_hook(projection_after(i, key, indices, width)))
                if mlp.bf16_down is not None:
                    handles.append(mlp.bf16_down.register_forward_pre_hook(gated_before(i, high.nonzero().flatten(), width)))
                if mlp.int2_down is not None:
                    handles.append(mlp.int2_down.register_forward_pre_hook(gated_before(i, selected, width)))
        with packed_input_gradients(model):
            for j, (ids, labels, _) in enumerate(guide.records[:guide.fit_count]):
                positions = guide.position_samples[j][0].to(device)
                if len(positions) != 1:
                    raise ValueError('V16 preserves the single V15.5 sampled position')
                state.update(j=j, positions=positions, position=int(positions[0]))
                with torch.enable_grad():
                    loss = likelihood(model, ids.to(device), labels.to(device)) * coefficients[j]
                    loss.backward(); calls['backward'] += 1
                if j % 16 == 0:
                    emit(event='shared_mlp_attention_backward', options_done=j, options_total=guide.fit_count)
    finally:
        for handle in handles:
            handle.remove()
    if calls != dict(forward=2 * guide.fit_count, backward=guide.fit_count):
        raise AssertionError('Shared model-pass contract violated')
    result = []; fingerprints = []
    for i in range(len(factors)):
        if len(inputs[i]) != guide.fit_count or len(gradients[i]) != guide.fit_count or len(records[i]) != guide.fit_count:
            raise AssertionError('Incomplete shared statistics')
        digests = {}
        for family, values in [('mlp', gradients[i]), ('attn', [row['g'] for row in records[i]])]:
            digest = hashlib.sha256()
            for value in values:
                digest.update(value.contiguous().numpy().tobytes())
            digests[family] = digest.hexdigest()
        fingerprints.append(digests)
        result.append(dict(mlp=dict(**local_values[i], inputs=inputs[i], gradients=gradients[i], relevance=relevance[i]['mlp'].cpu() / guide.fit_count),
                           attn=dict(records=records[i], relevance=relevance[i]['attn'].cpu() / guide.fit_count)))
    return result, dict(protocol='v16_1_shared_v155_margin_current_student', observations=observed,
                        mean_gold_margin=sum(losses) / len(losses), fit_questions=len(fit_groups),
                        gradient_sha256=fingerprints, model_forward_calls=calls['forward'],
                        model_backward_calls=calls['backward'], expected_v155_forward_calls=2 * guide.fit_count,
                        expected_v155_backward_calls=guide.fit_count)
