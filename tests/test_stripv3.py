import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, MistralConfig, MistralForCausalLM, BertTokenizerFast
from models.stripv3_model import build_model, save_export, load_export, adapter_state
from models.stripv3_layer import SpectralLinear, FactorizedLinear, LatentAttention, export_linear
from methods.stripv3.stripv3_runtime import split_rows, Compression, fit, collect, evaluate

DTYPE = torch.bfloat16
DEVICE = torch.device('cuda' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'cpu')


def tiny(kind='llama'):
    cfg, cls = {'llama':(LlamaConfig,LlamaForCausalLM), 'qwen2':(Qwen2Config,Qwen2ForCausalLM),
                'mistral':(MistralConfig,MistralForCausalLM)}[kind]
    config = cfg(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                 pad_token_id=0, bos_token_id=1, eos_token_id=2, sliding_window=None)
    config._attn_implementation = 'eager'
    return cls(config).to(device=DEVICE,dtype=DTYPE).eval()


def examples():
    return [dict(id=str(i),input_ids=torch.tensor([1,3+i,8,9,10,2]),
                 labels=torch.tensor([-100,-100,-100,9,10,2]),prompt_length=3) for i in range(2)]


class StripV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self): torch.manual_seed(44)

    def test_split_determinism_and_disjointness(self):
        rows = [dict(id=str(i),prompt=f'question {i}',response='answer') for i in range(50)]
        pools = split_rows(rows,'boolq')
        self.assertEqual(pools,split_rows(list(reversed(rows)),'boolq'))
        self.assertEqual([len(v) for v in pools.values()],[40,4,3,3])
        with self.assertRaisesRegex(ValueError,'nonempty'): split_rows(rows[:5],'boolq')

    def test_factorized_recovery_and_export(self):
        model = build_model(tiny(), ['down_proj'], r=2,lora_alpha=4).to(DTYPE)
        module = model.model.model.layers[0].mlp.down_proj
        self.assertTrue(all(n.endswith('lora_scaling') for n,p in model.named_parameters() if p.requires_grad))
        self.assertFalse(any('lora_A' in n or 'lora_B' in n for n,p in model.named_parameters()))
        weight = module.original_weight.detach().float()
        x = torch.randn(2,3,24,device=DEVICE,dtype=DTYPE)
        torch.testing.assert_close(module(x),F.linear(x,module.original_weight),rtol=0,atol=0)
        module.active=torch.tensor([0,2,4,6],device=DEVICE)
        module.compressed=True
        with torch.no_grad(): module.lora_scaling.fill_(.2)
        output=module(x)
        output.float().square().mean().backward()
        self.assertGreater(module.lora_scaling.grad[0].abs().item(),0)
        self.assertEqual(module.lora_scaling.grad[1].item(),0) # deleted native direction cannot return
        self.assertFalse(module.U.requires_grad)
        self.assertFalse(module.V.requires_grad)
        exported = export_linear(module)
        torch.testing.assert_close(output,exported(x),rtol=0,atol=0)
        self.assertNotIn('weight',exported.state_dict())
        self.assertLess(sum(t.numel() for t in exported.state_dict().values()),weight.numel())
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            deployed = save_export(model,tmp,{'test':True})
            ids = examples()[0]['input_ids'][None].to(DEVICE)
            expected = deployed(ids).logits
            loaded,metadata = load_export(tmp,DEVICE)
            self.assertTrue(metadata['test'])
            self.assertTrue(all(p.dtype==DTYPE for p in loaded.parameters()))
            torch.testing.assert_close(loaded(ids).logits,expected,rtol=0,atol=0)

    def test_kv_identity_projection_cache_and_reload(self):
        for kind in ('llama','qwen2','mistral'):
            with self.subTest(kind=kind), torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
                model = tiny(kind)
                ids = torch.tensor([[1,3,8,9,10]],device=DEVICE)
                original = model(ids).logits
                offset_positions = torch.arange(7,12,device=DEVICE)[None]
                offset_original = model(ids,position_ids=offset_positions).logits
                for block in model.model.layers:
                    eye = torch.eye(4,device=DEVICE,dtype=DTYPE).expand(2,-1,-1).clone()
                    block.self_attn = LatentAttention(block.self_attn,eye,eye.clone())
                torch.testing.assert_close(model(ids).logits,original,atol=.002,rtol=.02)
                torch.testing.assert_close(model(ids,position_ids=offset_positions).logits,
                                           offset_original,atol=.002,rtol=.02)
                # Differing K/V ranks, nontrivial basis, GQA.
                for block in model.model.layers:
                    q = torch.linalg.qr(torch.randn(2,4,4,device=DEVICE)).Q.to(DTYPE)
                    block.self_attn.key_basis = q[:,:,:2].clone()
                    block.self_attn.value_basis = q[:,:,:3].clone()
                full = model(ids,use_cache=False).logits
                padded = torch.cat((ids,torch.tensor([[1,4,8,0,0]],device=DEVICE)),0)
                mask = torch.tensor([[1,1,1,1,1],[1,1,1,0,0]],device=DEVICE)
                batched = model(padded,attention_mask=mask).logits
                torch.testing.assert_close(batched[1,:3],model(padded[1:2,:3]).logits[0],atol=.003,rtol=.02)
                batch_out = model(padded[:,:3],use_cache=True)
                batch_out.past_key_values.reorder_cache(torch.tensor([1,0],device=DEVICE))
                continuation = model(padded.flip(0)[:,3:4],past_key_values=batch_out.past_key_values,use_cache=True).logits
                torch.testing.assert_close(continuation[:,-1],model(padded.flip(0)[:,:4]).logits[:,-1],atol=.003,rtol=.02)
                cache,outputs = None,[]
                for t in range(ids.shape[1]):
                    out = model(ids[:,t:t+1],past_key_values=cache,use_cache=True,
                                attention_mask=torch.ones(1,t+1,device=DEVICE,dtype=torch.long))
                    cache = out.past_key_values; outputs.append(out.logits)
                torch.testing.assert_close(torch.cat(outputs,1),full,atol=.003,rtol=.02)
                for layer in cache.layers:
                    self.assertEqual(layer.keys.shape,(1,2,5,2))
                    self.assertEqual(layer.values.shape,(1,2,5,3))
                    self.assertEqual(layer.keys.dtype,DTYPE)
                before = cache.layers[0].keys.clone()
                cache.reorder_cache(torch.tensor([0],device=DEVICE))
                torch.testing.assert_close(before,cache.layers[0].keys)
                save_export(model,tmp,{'stage':'kv_cache'})
                loaded,_ = load_export(tmp,DEVICE)
                torch.testing.assert_close(loaded(ids).logits,full,rtol=0,atol=0)
                with self.assertRaisesRegex(ValueError,'different STRIPv3'):
                    loaded(ids[:,:1],past_key_values=cache,use_cache=True)
                # Exact projected-reference attention algebra, original scaling.
                attn=model.model.layers[0].self_attn
                h=torch.randn(1,3,16,device=DEVICE,dtype=DTYPE)
                cos=torch.ones(1,3,4,device=DEVICE,dtype=DTYPE)
                sin=torch.zeros_like(cos)
                actual,_=attn(h,(cos,sin))
                from transformers.models.llama.modeling_llama import repeat_kv
                q=attn.q_proj(h).view(1,3,4,4).transpose(1,2)
                k=attn.k_proj(h).view(1,3,2,4).transpose(1,2)
                v=attn.v_proj(h).view(1,3,2,4).transpose(1,2)
                k=(k@attn.key_basis)@attn.key_basis.transpose(-2,-1)
                v=(v@attn.value_basis)@attn.value_basis.transpose(-2,-1)
                score=q@repeat_kv(k,2).transpose(-2,-1)*attn.scaling
                score=score.masked_fill(torch.ones(3,3,device=DEVICE,dtype=torch.bool).triu(1),torch.finfo(DTYPE).min)
                weights=score.softmax(-1,dtype=torch.float32).to(DTYPE)
                ref=attn.o_proj((weights@repeat_kv(v,2)).transpose(1,2).reshape(1,3,16))
                torch.testing.assert_close(actual,ref,atol=.003,rtol=.03)

    def test_scaling_trajectory_and_rejection_rollback(self):
        model = build_model(tiny(), ['model.layers.0.mlp.down_proj'], r=2,lora_alpha=4).to(DTYPE)
        args = SimpleNamespace(stripv3_stage='backbone',stripv3_layers=[0],stripv3_max_positions=3,
            stripv3_selector='trajectory',stripv3_rank_multiple=2,stripv3_objective='memory',
            stripv3_rounds=1,stripv3_candidates=1,stripv3_recovery_steps=1,
            stripv3_local_tolerance=0.,stripv3_task_tolerance=0.,stripv3_retention_tolerance=0.,seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            c=Compression(model,args,tmp)
            layer=next(iter(c.modules.values()))
            with torch.no_grad(): layer.lora_scaling.fill_(.125)
            c.refresh(examples())
            name=next(iter(c.modules))
            before=c.history[name]['last'].clone()
            c.refresh(examples())
            torch.testing.assert_close(c.history[name]['last'],before,rtol=0,atol=0)
            torch.testing.assert_close(c.history[name]['variation'],torch.zeros_like(c.history[name]['variation']))
            states=adapter_state(model)
            def damage(model, ex):
                return [2.] if layer.compressed else [1.]
            with patch('methods.stripv3.stripv3_runtime.timing',return_value=1.), patch('methods.stripv3.stripv3_runtime.evaluate',side_effect=damage), patch('methods.stripv3.stripv3_runtime.fit'):
                _,accepted=c.search(dict(fit=examples(),guide=examples(),search=examples()))
            self.assertEqual(accepted,[])
            self.assertFalse(layer.compressed)
            for key,value in states.items(): torch.testing.assert_close(adapter_state(model)[key],value,rtol=0,atol=0)

    def test_native_v_shared_cache_and_paired_candidates(self):
        for kind in ('llama','qwen2','mistral'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                model=build_model(tiny(kind),r=2,lora_alpha=1).to(DTYPE).eval()
                args=SimpleNamespace(stripv3_stage='kv_cache',stripv3_layers=[0,1],stripv3_max_positions=3,
                    stripv3_selector='trajectory',stripv3_rank_multiple=2,stripv3_kv_rank_multiple=2,
                    stripv3_cache_length=32,seed=42)
                c=Compression(model,args,tmp)
                c.select_scaling_directions(examples())
                self.assertEqual(len(c.modules),12)
                pair=next((name,ids) for name,ids in c.proposals() if '::qk' in name and len(ids)==2)
                saved=c.install(*pair)
                self.assertTrue(all(c.modules[n].compressed for n in pair[1]))
                c.undo(pair[0],saved)
                self.assertTrue(all(not c.modules[n].compressed for n in pair[1]))
                # Bias coverage matters for Qwen's V projection as well as GQA.
                for name,m in c.modules.items():
                    if name.endswith('v_proj'):
                        m.active=torch.tensor([0,2,4],device=DEVICE);m.compressed=True
                        if m.bias is not None: m.bias.fill_(.125)
                        with torch.no_grad(): m.lora_scaling.fill_(.125)
                # Compare latent-V attention to the original attention with full V reconstruction.
                reference=copy.deepcopy(model.model)
                from transformers.models.llama.modeling_llama import LlamaAttention
                from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
                from transformers.models.mistral.modeling_mistral import MistralAttention
                attention_cls={'llama':LlamaAttention,'qwen2':Qwen2Attention,'mistral':MistralAttention}[kind]
                for i,block in enumerate(reference.model.layers):
                    old=block.self_attn
                    attention=attention_cls(reference.config,i).to(device=DEVICE,dtype=DTYPE)
                    for attr in ('q_proj','k_proj','v_proj','o_proj'): setattr(attention,attr,getattr(old,attr))
                    block.self_attn=attention
                ids=examples()[0]['input_ids'][None].to(DEVICE)
                model.eval();reference.eval()
                with torch.no_grad():
                    full=model(ids,use_cache=False).logits
                    torch.testing.assert_close(full,reference(ids,use_cache=False).logits,atol=.003,rtol=.03)
                    cache=None;pieces=[]
                    for i in range(ids.shape[1]):
                        out=model(ids[:,i:i+1],past_key_values=cache,use_cache=True)
                        cache=out.past_key_values;pieces.append(out.logits)
                    torch.testing.assert_close(torch.cat(pieces,1),full,atol=.003,rtol=.03)
                    self.assertEqual(cache.layers[0].values.shape,(1,1,6,3))
                    # Native V coordinates and a compressed post-RoPE K coexist.
                    for m in c.key_modules.values():
                        m.key_basis=torch.eye(4,device=DEVICE,dtype=DTYPE)[:,:2].expand(2,-1,-1).clone()
                    with self.assertRaisesRegex(ValueError,'different STRIPv3'):
                        model(ids[:,:1],past_key_values=cache,use_cache=True)
                    fresh=model(ids,use_cache=True)
                    torch.testing.assert_close(fresh.logits,model(ids,use_cache=False).logits,rtol=0,atol=0)
                    self.assertEqual(fresh.past_key_values.layers[0].keys.shape,(1,2,6,2))
                    self.assertEqual(fresh.past_key_values.layers[0].values.shape,(1,1,6,3))
                    cache.reorder_cache(torch.tensor([0],device=DEVICE))
                    save_export(model,tmp,{'native_value_latent':True})
                    loaded,_=load_export(tmp,DEVICE)
                    torch.testing.assert_close(loaded(ids).logits,model(ids).logits,atol=0,rtol=0)
                    out=loaded(ids,use_cache=True)
                    self.assertEqual(out.past_key_values.layers[0].values.shape,(1,1,6,3))

    def test_runner_train_search_predict_both_stages(self):
        import run_reasoning,run_generation,run_code
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=root/'base';base.mkdir()
            (base/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquestion\nanswer\nyes\nno\n')
            tok=BertTokenizerFast(vocab_file=str(base/'vocab.txt'),eos_token='[SEP]',bos_token='[CLS]')
            tok.save_pretrained(base)
            tiny().cpu().save_pretrained(base)
            (root/'train.jsonl').write_text('\n'.join(json.dumps(dict(prompt=f'question {i}',response='yes')) for i in range(34)))
            (root/'eval.jsonl').write_text(json.dumps(dict(prompt='new question',response='no')))
            common=['--mode','stripv3','--torch_dtype','bfloat16','--model_name_or_path',str(base),
                '--task_name','boolq','--max_source_length','12','--max_target_length','6','--max_new_tokens','2',
                '--lora_rank','2','--lora_alpha','4','--log_dir',str(root/'logs'),'--statistics_dir',str(root/'stats'),
                '--max_train_steps','2','--num_warmup_steps','0','--learning_rate','.001',
                '--stripv3_layers','0','--stripv3_rank_multiple','2','--stripv3_kv_rank_multiple','2',
                '--stripv3_recovery_steps','1','--stripv3_rounds','1','--stripv3_candidates','1',
                '--stripv3_benchmark_repeats','1','--stripv3_benchmark_decode_tokens','1',
                '--stripv3_objective','memory','--stripv3_task_tolerance','10','--stripv3_local_tolerance','10']
            for stage in ('backbone','kv_cache'):
                run_reasoning.main(common+['--stripv3_stage',stage,'--train_file',str(root/'train.jsonl'),
                    '--validation_file',str(root/'eval.jsonl'),'--output_dir',str(root/stage)])
                selected=json.loads((root/stage/'selected_structure.json').read_text())
                self.assertEqual(len(selected['accepted']),1)
                self.assertTrue((root/stage/'audit_metrics.json').exists())
                state=torch.load(root/stage/'scaling'/'scaling.pt',weights_only=True)
                self.assertEqual(len(state),6)
                self.assertTrue(all(n.endswith('lora_scaling') for n in state))
                self.assertFalse(any('gate_proj' in n for n in state))
                runner=run_code if stage=='backbone' else run_generation
                runner.main(common+['--action','predict','--adapter_path',str(root/stage),
                    '--validation_file',str(root/'eval.jsonl'),'--output_dir',str(root/(stage+'_predict'))])
                self.assertEqual(json.loads((root/stage/'predictions.json').read_text()),
                                 json.loads((root/(stage+'_predict')/'predictions.json').read_text()))


if __name__=='__main__': unittest.main()
