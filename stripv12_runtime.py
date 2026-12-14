"""Frozen Qwen3 MLP component allocation. See ver12.md."""
import csv
import heapq
import json
import math
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from strip_common import evaluate, make_logger as structured_logger
from stripv11_layers import svd, tensor_bytes
from stripv11_select import STOPWORDS

MODES = ('stripv12_activation', 'stripv12_semantic', 'stripv12_sensitivity')
BITS = (2, 4, 8, 16)
PROJS = ('gate_proj', 'up_proj', 'down_proj')


def prepare(args):
    if args.adapter_path or args.torch_dtype not in (None, 'bfloat16') or args.max_eval_samples is not None:
        raise ValueError('V12 requires frozen BF16 weights and the full evaluation split')
    if args.stripv12_samples < 1 or not 0 <= args.stripv12_lambda < math.inf:
        raise ValueError('Invalid V12 calibration settings')
    from mlp_baselines import LENGTH
    if args.task_name not in LENGTH:
        raise ValueError(f'V12 requires a reasoning task from {list(LENGTH)}')
    if args.max_length is None:
        args.max_length = LENGTH[args.task_name]
    data = Path('cache/stripv6_reasoning_matched_raw')
    args.train_file = args.train_file or str(data/f'{args.task_name}-train.jsonl')
    args.validation_file = args.validation_file or str(data/f'{args.task_name}-eval.jsonl')
    args.torch_dtype = 'bfloat16'
    args.reasoning_input_format = 'prompt_response'
    subdir = Path('stripv12') / args.mode / Path(args.model_name_or_path).name / args.task_name
    for key, root in [('output_dir','outputs'), ('log_dir','logs')]:
        value = getattr(args,key)
        path = Path(root)/subdir if value in (None,'logs','outputs/lora') else Path(value)
        path.mkdir(parents=True, exist_ok=True)
        setattr(args, key, str(path))


def make_logger(args):
    return structured_logger(args, mode=args.mode)


def log_record(logger, event_type, **fields):
    logger.info(json.dumps(dict(type=event_type, **fields), indent=2, default=str))


class Rows(nn.Module):
    """One independently packed row per component."""
    def __init__(self, x, bits):
        super().__init__()
        self.bits, self.width = bits, x.size(1)
        if bits == 16:
            self.register_buffer('codes', x.bfloat16().contiguous())
            return
        blocks = F.pad(x.float(), (0, -self.width % 64)).reshape(len(x), -1, 64)
        limit = 3 if bits == 2 else (1 << (bits-1))-1
        scale = blocks.abs().amax(-1) / limit
        if bits != 2:
            scale.masked_fill_(scale == 0, 1)
        self.register_buffer('scale', scale)
        z = blocks / scale.masked_fill(scale == 0, 1).unsqueeze(-1)
        if bits == 2:
            code = (z > -2).byte() + (z > 0).byte() + (z > 2).byte()
        else:
            code = (z.round().clamp(-limit, limit) + limit).byte()
        n = 8 // bits
        packed = code[..., ::n].clone()
        for j in range(1,n):
            packed |= code[..., j::n] << (bits*j)
        self.register_buffer('codes', packed.contiguous())

    def unpack(self):
        if self.bits == 16:
            return self.codes.float()
        b = self.bits
        values = torch.stack([(self.codes >> i) & ((1 << b)-1)
                              for i in range(0,8,b)], -1).flatten(-2).float()
        values = values*2-3 if b == 2 else values-((1 << (b-1))-1)
        return (values*self.scale.unsqueeze(-1)).flatten(1)[:, :self.width]


class Projection(nn.Module):
    def __init__(self, ut, sigma, vt, assignment):
        super().__init__()
        self.groups = nn.ModuleList()
        for b in BITS:
            ids = [i for i, value in enumerate(assignment) if value == b]
            if ids:
                group = nn.Module()
                group.left = Rows(ut[ids], b)
                group.right = Rows(vt[ids], b)
                group.register_buffer('sigma', sigma[ids].bfloat16())
                self.groups.append(group)

    def forward(self, x):
        result = 0
        for group in self.groups:
            h = F.linear(x, group.right.unpack().to(x.dtype))
            result = result + F.linear(h * group.sigma, group.left.unpack().to(x.dtype).T)
        return result


def costs(m, n):
    groups = math.ceil(m/64) + math.ceil(n/64)
    return [groups*(8*b+4)+2 for b in BITS[:-1]] + [2*(m+n)+2]


def losses(mode, ut, s, vt, x, fmt, strength):
    a = (x.float() @ vt.T)*s
    energy = a.square().mean(0)
    if mode == 'stripv12_sensitivity':
        result = []
        for b in BITS:
            left = Rows(ut,b).unpack()
            c = (x.float() @ Rows(vt,b).unpack().T)*s.bfloat16().float()
            # Accumulate the quadratic terms in FP64 to limit cancellation.
            u, v = ut.double(), left.double()
            p, q = a.double(), c.double()
            error = (p.square().mean(0)*u.square().sum(1)
                     + q.square().mean(0)*v.square().sum(1)
                     - 2*(p*q).mean(0)*(u*v).sum(1))
            result.append(error.clamp_min(0))
        return torch.stack(result,1)
    if mode == 'stripv12_semantic':
        ratio = torch.full_like(energy, .5)
        if fmt.any() and (~fmt).any():
            sem = a[~fmt].square().mean(0)
            total = sem + a[fmt].square().mean(0)
            ratio = torch.where(total > 0, sem/total, ratio)
        energy = energy*(1+strength*ratio)
    return torch.stack([energy * 2.**(-2*b) for b in BITS],1)


def allocate(items, budget):
    # Each item is a pair of four losses and four byte costs.
    chosen = [0]*len(items)
    remaining = budget - sum(c[0] for _,c in items)
    if remaining < 0:
        raise ValueError(f'INT2 exceeds the MLP byte budget by {-remaining} bytes')
    heap = []
    def offer(i):
        loss, cost = items[i]
        old = chosen[i]
        options = [((loss[j]-loss[old])/(cost[j]-cost[old]), i, j)
                   for j in range(old+1,4) if loss[j]<loss[old]
                   and 0 < cost[j]-cost[old] <= remaining]
        if options:
            heapq.heappush(heap,min(options))
    for i in range(len(items)):
        offer(i)
    while heap:
        _,i,j = heapq.heappop(heap)
        cost = items[i][1]
        delta = cost[j]-cost[chosen[i]]
        if delta <= remaining:
            remaining -= delta
            chosen[i] = j
        offer(i)
    return [BITS[j] for j in chosen], budget-remaining


def collect(model, loader, tokenizer, device):
    layers = model.backbone.model.layers
    captures = {(i,p): [] for i in range(len(layers)) for p in ('gate_proj','down_proj')}
    flags = []
    handles = []
    def capture(key):
        def hook(module, inputs):
            captures[key].append(inputs[0][visible].cpu())
        return hook
    try:
        for key in captures:
            i,p = key
            handles.append(getattr(layers[i].mlp,p).register_forward_pre_hook(capture(key)))
        for batch in loader:
            visible = batch['attention_mask'].to(device).bool()
            for ids, mask in zip(batch['input_ids'],batch['attention_mask']):
                tokens = [tokenizer.decode([idx], clean_up_tokenization_spaces=False)
                          for idx in ids[mask.bool()].tolist()]
                for j,t in enumerate(tokens):
                    label = (t.strip() in list('ABCDE12345') and j+1<len(tokens)
                             and tokens[j+1].startswith(':') and (j==0 or tokens[j-1].endswith('\n')))
                    flags.append(label or '\n' in t or ':' in t or t.strip().lower() in STOPWORDS)
            model(**{k:v.to(device) for k,v in batch.items()})
    finally:
        for handle in handles:
            handle.remove()
    return captures, torch.tensor(flags,device=device,dtype=torch.bool)


@torch.no_grad()
def run(model, guide, official, args, logger, *, tokenizer, symbols, **kwargs):
    device = next(model.parameters()).device
    root = Path(args.output_dir)
    layers = model.backbone.model.layers
    captures, fmt = collect(model,guide,tokenizer,device)
    items, specs, budget = [], [], 0
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for i,layer in enumerate(layers):
            for name in PROJS:
                proj = getattr(layer.mlp,name)
                if proj.bias is not None or proj.weight.dtype != torch.bfloat16:
                    raise ValueError('Expected bias-free BF16 Qwen3 projections')
                m,n = proj.weight.shape
                budget += m*math.ceil(n/64)*36  # packed dense W4 + FP32 scale
                key = (i, 'gate_proj' if name=='up_proj' else name)
                x = torch.cat(captures[key]).to(device)
                u,s,vt = svd(proj.weight)
                scores = losses(args.mode,u.T,s,vt,x,fmt,args.stripv12_lambda)
                if not torch.isfinite(scores).all():
                    raise ValueError(f'Nonfinite component loss at layer {i} {name}')
                file = Path(tmp)/f'{i}_{name}.pt'
                torch.save((u.T.contiguous(),s,vt.contiguous()),file)
                specs.append((i,name,file,len(items),len(s)))
                cost = costs(m,n)
                items.extend((row,cost) for row in scores.tolist())
                del u,s,vt,x,scores
            log_record(logger,'calibration',layer=i)
        del captures
        assignment,used = allocate(items,budget)
        actual = 0
        with (root/'allocation.csv').open('w') as f, (root/'component_scores.csv').open('w') as g:
            table, scores = csv.writer(f), csv.writer(g)
            table.writerow(['layer','projection','component','bits','bytes','loss'])
            scores.writerow(['layer','projection','component','loss2','loss4','loss8','loss16'])
            for i,name,file,start,count in specs:
                bits = assignment[start:start+count]
                factors = torch.load(file,map_location=device,weights_only=True)
                module = Projection(*factors,bits).eval()
                setattr(layers[i].mlp,name,module)
                actual += tensor_bytes(module)
                del factors
                file.unlink()
                for j,b in enumerate(bits):
                    loss,cost = items[start+j]
                    k = BITS.index(b)
                    table.writerow([i,name,j,b,cost[k],loss[k]])
                    scores.writerow([i,name,j,*loss])
    if actual != used or used > budget:
        raise AssertionError(f'Packed bytes {actual}, planned {used}, budget {budget}')
    score,(logits,targets) = evaluate(model,official,device)
    if len(targets)!=len(official.dataset) or not torch.isfinite(logits).all():
        raise ValueError('Invalid evaluation')
    result = dict(mode=args.mode,task=args.task_name,model=args.model_name_or_path,
                  optimization_steps=0,budget_bytes=budget,mlp_bytes=actual,
                  model_tensor_bytes=tensor_bytes(model),format_tokens=int(fmt.sum()),
                  calibration_tokens=len(fmt),component_counts={b:assignment.count(b) for b in BITS},**score)
    with (root/'predictions.jsonl').open('w') as f:
        for i,(p,t) in enumerate(zip(logits.argmax(-1).tolist(),targets.tolist())):
            print(json.dumps(dict(id=i,prediction=symbols[p],reference=symbols[t])),file=f)
    (root/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    log_record(logger,'evaluation',**result)
    return result
