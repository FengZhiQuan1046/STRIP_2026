"""Audit all task inputs/golds and native-builder tensors; score sample parity with GISP."""
import sys,json,csv,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from methods.stripv14.evaluation import CACHE, TASKS, HARNESS, task_for, Loader, evaluate, validate_document, siqa_choices
from methods.stripv14.gisp_data import build_records, native_records, NATIVE
from lm_eval import utils
from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks import TaskManager
from lm_eval.models.huggingface import HFLM
from lm_eval.evaluator import evaluate as native_evaluate

DEST=Path('logs/verification/stripv14/gisp_all_datasets');DEST.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
tok.padding_side='left'
config=Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=128,num_hidden_layers=1,
    num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096,tie_word_embeddings=True)
config._attn_implementation='sdpa';model=Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
manager=TaskManager();rows=[];details={};examples={};calibration_examples={}
for name in TASKS:
    print('AUDIT',name,flush=True)
    records,validation,groups,manifest=build_records(name,tok,4096,0)
    calibration_status='task-derived extension; no native GISP SIQA builder'
    literal_flag_differences=0
    if name in NATIVE:
        literal,literal_validation,_,literal_manifest=native_records(name,tok,4096,0,correct=False)
        assert len(literal)==len(records)
        assert torch.equal(literal_validation.input_ids,validation.input_ids),(name,'native validation encoding mismatch')
        assert literal_manifest['used_tokens']==manifest['used_tokens']
        for a,b in zip(literal,records):
            assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]),(name,'native token/label mismatch')
            literal_flag_differences+=bool(a[2])!=bool(b[2])
        if name=='winogrande':
            assert literal_flag_differences>0
            calibration_status='native tensors identical; string-label bug corrected'
        else:
            assert literal_flag_differences==0
            calibration_status='native IDs/labels/flags identical'
    calibration_examples[name]=dict(native_builder=manifest['native_builder'],source=manifest['builder'],options=[])
    for ids,labels,positive in groups[0]['records']:
        positions=(labels[0]!=-100).nonzero().flatten();start=int(positions[0]);end=int(positions[-1])+1
        calibration_examples[name]['options'].append(dict(context=tok.decode(ids[0,:start],clean_up_tokenization_spaces=False),
            continuation=tok.decode(ids[0,start:end],clean_up_tokenization_spaces=False),is_positive=bool(positive),padding_tokens=ids.shape[1]-end))
    t=task_for(name);yaml=Path(manager.task_index[TASKS[name]]['yaml_path'])
    cfg=utils.load_yaml_config(str(yaml));cfg['dataset_kwargs']=dict(cache_dir=str(CACHE/'gisp_datasets'))
    literal_siqa_bug=False
    if name=='siqa':
        original=ConfigurableTask(config=dict(cfg));original.set_config('num_fewshot',0)
        literal_siqa_bug=any('{{' in c or '}}' in c for c in original.doc_to_choice(original.dataset['train'][0]))
        cfg['doc_to_choice']=siqa_choices
    ref=ConfigurableTask(config=cfg);ref.set_config('num_fewshot',0)
    d=t.test_docs() if t.has_test_docs() else t.validation_docs()
    rd=ref.test_docs() if ref.has_test_docs() else ref.validation_docs()
    assert len(d)==len(rd)
    # Validate every original training label and rendered choice, not just two examples.
    train=t.training_docs();train_counts=set()
    for doc in train:
        gold=validate_document(name,t,doc);train_counts.add(len(t.doc_to_choice(doc)))
    digest=hashlib.sha256();ref_digest=hashlib.sha256();request_count=0
    for i,(doc,reference_doc) in enumerate(zip(d,rd)):
        gold=validate_document(name,t,doc);other=validate_document(name,ref,reference_doc);assert gold==other
        req=t.construct_requests(doc,t.fewshot_context(doc,0),metadata=(TASKS[name],i,1))
        expected=ref.construct_requests(reference_doc,ref.fewshot_context(reference_doc,0),metadata=(TASKS[name],i,1))
        args=[r.args for r in req];reference_args=[r.args for r in expected]
        assert args==reference_args and len(req)==len(t.doc_to_choice(doc)),(name,i,'request mismatch')
        assert all(isinstance(a,str) and isinstance(b,str) and bool(b) for a,b in args),(name,i,'empty continuation')
        digest.update(json.dumps(args,ensure_ascii=False).encode());ref_digest.update(json.dumps(reference_args,ensure_ascii=False).encode());request_count+=len(req)
        # Native scorer must identify the known gold consistently for all documents.
        fake=[(0. if j==gold else -100.,False) for j in range(len(req))]
        assert t.process_results(doc,fake)['acc']==1. and ref.process_results(reference_doc,fake)['acc']==1.
        if i==0:examples[name]=dict(contexts=[a for a,b in args],continuations=[b for a,b in args],gold_index=gold)
    assert digest.hexdigest()==ref_digest.hexdigest()
    loader=Loader(name,tok,docs=d.select(range(2)),batch=1);score,_=evaluate(model,loader,'cpu')
    expected=native_evaluate(HFLM(pretrained=model,tokenizer=tok,batch_size=1),{TASKS[name]:ref},limit=2,bootstrap_iters=0,log_samples=False)['results'][TASKS[name]]
    for metric in ('acc','acc_norm'):
        if metric in score:assert abs(score[metric]-expected[metric+',none'])<1e-12,(name,metric)
    row=dict(dataset=name,calibration_status=calibration_status,calibration_questions=len(groups),
        calibration_option_sequences=len(records),native_flag_corrections=literal_flag_differences,
        all_train_labels_checked=len(train),train_option_counts='/'.join(map(str,sorted(train_counts))),
        official_split='test' if t.has_test_docs() else 'validation',official_examples_checked=len(d),official_requests_checked=request_count,
        requests_and_golds_identical=True,score_parity_samples=2,score_parity=True,
        available_metrics='/'.join(score['available_metrics']),literal_siqa_template_bug=literal_siqa_bug)
    rows.append(row);details[name]=dict(**manifest,source_task_yaml=str(yaml),source_task_sha256=hashlib.sha256(yaml.read_bytes()).hexdigest(),
        request_sha256=digest.hexdigest(),evaluation_dataset_fingerprint=getattr(d,'_fingerprint',None),audit=row)
    with (DEST/'dataset_protocol_audit.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (DEST/'dataset_protocol_audit.json').write_text(json.dumps(details,indent=2)+'\n')
    (DEST/'calibration_examples.json').write_text(json.dumps(calibration_examples,indent=2,ensure_ascii=False)+'\n')
    (DEST/'evaluation_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
    print('PASS',name,len(d),'official examples;',len(train),'training labels',flush=True)
print('ALL EIGHT DATASET PROTOCOL CHECKS PASS',flush=True)
