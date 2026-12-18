"""Execute GISP's unmodified OBQA builder with the existing local dataset cache."""
import ast,hashlib,json,logging,random
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from .evaluation import CACHE,task_for,Loader
SOURCE=Path(__file__).resolve().parents[2]/'GISP/modules/data/data_prune_ds.py'


def builder():
    # Execute the actual source definitions, not a rewritten tokenizer pipeline.
    # Restrict extraction to this self-contained builder and its two dependencies
    # so unrelated GISP framework imports cannot change the experiment environment.
    tree=ast.parse(SOURCE.read_text());names={'TokenizerWrapper','estimate_seqlen_openbookqa','get_openbookqa'}
    selected=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
    if len(selected)!=3:raise RuntimeError('GISP OBQA source definitions changed')
    def cached_dataset(path,*args,**kwargs):
        # The cached historical HF task uses the legacy alias for the same corpus.
        # Verify against the task dataset below; only its cache lookup name differs.
        if path=='allenai/openbookqa':path='openbookqa'
        kwargs['cache_dir']=str(CACHE/'gisp_datasets')
        return load_dataset(path,*args,**kwargs)
    env=dict(torch=torch,np=np,random=random,logger=logging.getLogger('gisp_obqa'),load_dataset=cached_dataset)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(SOURCE),'exec'),env)
    return env


class Guide:
    gisp_all_options=True
    def __init__(self,records):
        self.records=records;self.reset_cache()
    def reset_cache(self):self.prefix_inputs=[];self.cache_layer=None
    def cache_first(self,module,args,kwargs):
        from .calibration import move
        self.prefix_inputs.append((move(args,'cpu'),move({k:v for k,v in kwargs.items() if k!='past_key_values'},'cpu')))
    def run_cached(self,model,index,example):
        from .calibration import move
        device=next(model.parameters()).device;a,k=self.prefix_inputs[example]
        return model.model.layers[index](*move(a,device),**move(k,device))
    @torch.no_grad()
    def advance(self,model,index):
        from .calibration import move
        if self.cache_layer!=index:raise ValueError('GISP progressive prefix cache out of order')
        for example,(a,k) in enumerate(self.prefix_inputs):
            if example%512==0 and getattr(self,'progress',None):self.progress(dict(event='gisp_prefix_advance_progress',layer=index,options_done=example,options_total=len(self.records)))
            value=self.run_cached(model,index,example)
            value=value[0] if isinstance(value,tuple) else value
            value=move(value,'cpu')
            if a:a=(value,*a[1:])
            else:k=dict(k,hidden_states=value)
            self.prefix_inputs[example]=(a,k)
        self.cache_layer=index+1
    def __len__(self):return len(self.records)
    def __iter__(self):
        for example,(ids,labels,positive) in enumerate(self.records):
            if example%512==0 and getattr(self,'progress',None):self.progress(dict(event='gisp_capture_progress',cache_layer=self.cache_layer,options_done=example,options_total=len(self.records)))
            # Preserve all original padded token IDs. Derive the visible extent
            # from GISP's supervised answer span without retokenizing anything.
            visible=(labels[0]!=-100).nonzero().flatten()
            if not len(visible):raise ValueError('GISP emitted no answer tokens')
            mask=torch.arange(ids.shape[1])[None,:]<=int(visible[-1])
            yield dict(input_ids=ids,attention_mask=mask.long())


def prepare(tokenizer,*,max_tokens=512000//7,seed=0,search_size=64,verify_size=32,batch=4,artifact_dir=None):
    env=builder();records,validation,used=env['get_openbookqa'](max_tokens,seed,tokenizer)
    if not records or len(records)%4:raise ValueError('Incomplete GISP OBQA option groups')
    raw=task_for('obqa').training_docs();shuffled=raw.shuffle(seed)
    questions=len(records)//4
    # Confirm the cached corpus and question/label ordering, not just its HF alias.
    seqlen=env['estimate_seqlen_openbookqa'](shuffled,tokenizer,percentile=99,sample_size=2000,seed=seed)
    eligible=[]
    for index,doc in enumerate(shuffled):
        if all(len(tokenizer(t.strip(),add_special_tokens=False).input_ids)<seqlen for t in doc['choices']['text']):eligible.append(index)
        if len(eligible)==questions:break
    for i,index in enumerate(eligible):
        doc=shuffled[index];gold=doc['choices']['label'].index(doc['answerKey'].lstrip())
        flags=[bool(r[2]) for r in records[4*i:4*i+4]]
        if flags!=[j==gold for j in range(4)]:raise AssertionError('GISP/task corpus label ordering mismatch')
    end=eligible[-1]+1
    if len(raw)-end<search_size+verify_size:raise ValueError('Not enough disjoint training questions for validation')
    search=Loader('obqa',tokenizer,shuffled.select(range(end,end+search_size)),batch)
    verify=Loader('obqa',tokenizer,shuffled.select(range(end+search_size,end+search_size+verify_size)),batch)
    digest=hashlib.sha256()
    for ids,labels,positive in records:
        digest.update(ids.numpy().tobytes());digest.update(labels.numpy().tobytes());digest.update(bytes([bool(positive)]))
    manifest=dict(protocol='GISP get_openbookqa unmodified source definitions',source=str(SOURCE),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),seed=seed,max_tokens=max_tokens,used_tokens=used,
        reference_budget='GISP cmqa_no_pad: total_budget=512000 / 7 tasks',questions=questions,option_sequences=len(records),
        positive_sequences=sum(bool(r[2]) for r in records),negative_sequences=sum(not bool(r[2]) for r in records),
        sequence_length=seqlen,actual_length_min=min(r[0].shape[1] for r in records),actual_length_max=max(r[0].shape[1] for r in records),tensor_sha256=digest.hexdigest(),
        cache_alias=dict(requested='allenai/openbookqa',cached='openbookqa',config='main'),
        all_options_consumed_by_capture=True,labels_and_positive_flags_preserved=True,
        search_question_range=[end,end+search_size],verify_question_range=[end+search_size,end+search_size+verify_size],calibration_question_indices=eligible,
        evaluation='GISP lm_eval zero-shot openbookqa test, all 500 examples; acc and acc_norm',
        calibration_objective='V14 block reconstruction; GISP preprocessing reused, not its pruning optimizer')
    if artifact_dir is not None:
        dest=Path(artifact_dir);dest.mkdir(parents=True,exist_ok=True)
        lengths=np.asarray([r[0].numel() for r in records],dtype=np.int32)
        np.savez_compressed(dest/'gisp_obqa_calibration.npz',input_ids=np.concatenate([r[0].numpy().ravel() for r in records]),
            labels=np.concatenate([r[1].numpy().ravel() for r in records]),offsets=np.concatenate([[0],np.cumsum(lengths)]),
            is_positive=np.array([r[2] for r in records],dtype=bool),
            calibration_question_indices=np.asarray(eligible,dtype=np.int32),validation_encoding=validation.input_ids.numpy())
        manifest.pop('calibration_question_indices',None);manifest['tensor_artifact']=str(dest/'gisp_obqa_calibration.npz')
    return Guide(records),{'obqa':search},{'obqa':verify},manifest
