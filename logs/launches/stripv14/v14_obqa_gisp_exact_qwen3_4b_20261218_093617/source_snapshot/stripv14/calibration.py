"""Training-only features, original block probes, and disjoint balanced task splits."""
import torch
from stripv11_select import sample_positions,token_catalog


def move(value,device):
    if isinstance(value,torch.Tensor):return value.detach().to(device)
    if isinstance(value,tuple):return tuple(move(x,device) for x in value)
    if isinstance(value,list):return [move(x,device) for x in value]
    if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
    return value


@torch.no_grad()
def capture(model,guide,tokenizer=None,indices=None,max_positions=128,probes=1):
    gisp_all=getattr(guide,'gisp_all_options',False)
    layers=model.model.layers;indices=list(range(len(layers))) if indices is None else list(indices)
    records={i:dict(x=[],h=[],u=[],z=[],mlp_x=[],mlp_y=[],format=[],weights=[],cos=[],sin=[],example=[],positions=[],probes=[]) for i in indices}
    counters={i:0 for i in indices};chosen={};handles=[];context={};example=0
    device=next(model.parameters()).device
    fmt_ids=[]
    if tokenizer is not None:
        vocab=min(len(tokenizer),len(model.get_input_embeddings().weight))
        cache=getattr(tokenizer,'_stripv14_format_catalog',None)
        if cache is None or cache[0]!=vocab:
            ids=[r['token_id'] for r in token_catalog(tokenizer,vocab,['newline','colon','stopwords'])]
            tokenizer._stripv14_format_catalog=(vocab,ids)
        fmt_ids=tokenizer._stripv14_format_catalog[1]
    fmt_ids=torch.tensor(fmt_ids,dtype=torch.long,device=device)
    def select(i):
        if i not in chosen:
            mask=context['attention_mask'][0].bool();visible=mask.nonzero().flatten()
            flags=torch.isin(context['input_ids'][0],fmt_ids)
            limit=1 if gisp_all else min(8,max(1,max_positions//len(guide)),max_positions-counters[i])
            if limit==1 and len(visible):
                pos=visible[[(example*2654435761+104729)%len(visible)]]
                w=torch.ones(1,device=device)
            else:pos,w=sample_positions(visible,flags,limit)
            chosen[i]=(pos,w,flags[pos])
        return chosen[i]
    def input_hook(i,key):
        def hook(module,args):
            pos,_,_=select(i)
            if len(pos):records[i][key].append(args[0][0,pos].detach().cpu())
        return hook
    def attn_hook(i):
        def hook(module,args,kwargs):
            pos,w,flags=select(i)
            if not len(pos):return
            x=kwargs.get('hidden_states',args[0] if args else None)
            cos,sin=kwargs['position_embeddings']
            records[i]['x'].append(x[0,pos].detach().cpu())
            records[i]['cos'].append(cos[0,pos].detach().cpu());records[i]['sin'].append(sin[0,pos].detach().cpu())
            records[i]['format'].append(flags.cpu());records[i]['weights'].append(w.cpu())
            records[i]['example'].append(torch.full((len(pos),),example,dtype=torch.long))
            records[i]['positions'].append(pos.cpu())
            counters[i]+=len(pos)
        return hook
    def mlp_hook(i):
        def hook(module,args,output):
            pos,_,_=select(i)
            if len(pos):records[i]['mlp_y'].append(output[0,pos].detach().cpu())
        return hook
    probe_inputs={};attention_targets={}
    def attention_post(i):
        def hook(module,args,output):
            if i in probe_inputs:
                value=output[0] if isinstance(output,tuple) else output
                attention_targets[i]=value.detach().cpu()
        return hook
    def layer_pre(i):
        def hook(module,args,kwargs):
            if len(records[i]['probes'])<probes:
                probe_inputs[i]=(move(args,'cpu'),move({k:v for k,v in kwargs.items() if k!='past_key_values'},'cpu'))
        return hook
    def layer_post(i):
        def hook(module,args,output):
            if i in probe_inputs:
                a,k=probe_inputs.pop(i);target=output[0] if isinstance(output,tuple) else output
                records[i]['probes'].append(dict(args=a,kwargs=k,target=target.detach().cpu(),attention_target=attention_targets.pop(i)))
        return hook
    initialize_prefix=gisp_all and guide.cache_layer is None
    if initialize_prefix:handles.append(layers[0].register_forward_pre_hook(guide.cache_first,with_kwargs=True))
    try:
        for i in indices:
            l=layers[i]
            handles.extend([l.self_attn.register_forward_pre_hook(attn_hook(i),with_kwargs=True),
                l.self_attn.register_forward_hook(attention_post(i)),
                l.self_attn.o_proj.register_forward_pre_hook(input_hook(i,'h')),
                l.post_attention_layernorm.register_forward_pre_hook(input_hook(i,'u')),
                l.mlp.up_proj.register_forward_pre_hook(input_hook(i,'mlp_x')),
                l.mlp.down_proj.register_forward_pre_hook(input_hook(i,'z')),
                l.mlp.register_forward_hook(mlp_hook(i)),
                l.register_forward_pre_hook(layer_pre(i),with_kwargs=True),l.register_forward_hook(layer_post(i))])
        for example,batch in enumerate(guide):
            if batch['input_ids'].shape[0]!=1:raise ValueError('V14 guide loader must use batch size one')
            context={k:v.to(device) for k,v in batch.items()};chosen.clear()
            if gisp_all and len(indices)==1 and guide.cache_layer==indices[0]:
                guide.run_cached(model,indices[0],example)
            else:model.model(**context,use_cache=False,return_dict=True)
            if not gisp_all and all(v>=max_positions for v in counters.values()):break
    finally:
        for h in handles:h.remove()
    if initialize_prefix:guide.cache_layer=0
    for i,record in records.items():
        for key in list(record):
            if key!='probes':
                if not record[key]:raise ValueError(f'No calibration values for layer {i}/{key}')
                record[key]=torch.cat(record[key])
        record['weights']/=record['weights'].sum()
    return records


@torch.no_grad()
def probe_error(layer,record):
    device=next(layer.parameters()).device;errors=[]
    for item in record['probes']:
        value=layer(*move(item['args'],device),**move(item['kwargs'],device))
        value=value[0] if isinstance(value,tuple) else value
        target=item['target'].to(device).float()
        errors.append(float((value.float()-target).square().sum()/target.square().sum().clamp_min(1e-30)))
    return sum(errors)/len(errors) if errors else None
