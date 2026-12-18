"""CPU integration tests of V14's real attention, byte budgets, cache and serialization."""
import copy,tempfile,unittest
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM,MistralConfig,MistralForCausalLM
from methods.stripv14.layers import ReducedAttention
from methods.stripv14.calibration import capture
from methods.stripv14.allocation import deu_specs, compile_attention
from methods.stripv14.runtime import compress, CompressionSettings
from methods.stripv14.checkpoint import save_student, load_student
from methods.stripv14.evaluation import siqa_choices

torch.set_num_threads(4)

def make(kind='qwen3',layers=2):
    config,model={'qwen3':(Qwen3Config,Qwen3ForCausalLM),'llama':(LlamaConfig,LlamaForCausalLM),
        'mistral':(MistralConfig,MistralForCausalLM)}[kind]
    c=config(vocab_size=128,hidden_size=64,intermediate_size=256,num_hidden_layers=layers,
        num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=128,tie_word_embeddings=True)
    c._attn_implementation='sdpa';return model(c).eval().requires_grad_(False)


def guide():
    return [dict(input_ids=torch.randint(1,128,(1,12)),attention_mask=torch.ones((1,12),dtype=torch.long)) for _ in range(2)]


class V14Tests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42)

    def test_full_width_reconstruction_and_cache(self):
        for kind in ('qwen3','llama','mistral'):
            with self.subTest(kind=kind):
                base=make(kind,1);reference=copy.deepcopy(base);data=guide();record=capture(base,data,max_positions=16)[0]
                specs=deu_specs(base.model.layers[0].self_attn,record,0)
                module,meta=compile_attention(base.model.layers[0].self_attn,record,specs,
                    alignment=2,min_dim=2,temperature=False,couple=False)
                base.model.layers[0].self_attn=module
                self.assertEqual(meta['score_dim'],16)
                with torch.no_grad():
                    a=reference(data[0]['input_ids'],use_cache=True);b=base(data[0]['input_ids'],use_cache=True)
                    torch.testing.assert_close(a.logits,b.logits,rtol=2e-4,atol=2e-5)
                    token=torch.ones((1,1),dtype=torch.long)
                    a=reference(token,past_key_values=a.past_key_values,use_cache=True)
                    b=base(token,past_key_values=b.past_key_values,use_cache=True)
                    torch.testing.assert_close(a.logits,b.logits,rtol=2e-4,atol=2e-5)

    def test_four_global_budgets_and_reduced_cache(self):
        for rho in (.2,.3,.4,.5):
            with self.subTest(savings=rho):
                model=make().bfloat16();data=guide()
                settings=CompressionSettings(savings=rho,head_alignment=4,min_head_dim=4,min_deu_rank=2,
                    width_alignment=8,max_positions=16,refresh_calibration=True)
                result=compress(model,data,settings)
                self.assertLessEqual(result['after']['total_bytes'],result['target_bytes'])
                self.assertGreaterEqual(result['actual_savings'],rho)
                self.assertLessEqual(result['actual_savings'],rho+.005)
                self.assertEqual(result['algorithm'],'joint_progressive_block_reconstruction_v2')
                self.assertEqual(result['source_deus']['removed'],sum(v['removed'] for v in result['source_deus']['by_projection'].values()))
                self.assertTrue(all(isinstance(l.self_attn,ReducedAttention) for l in model.model.layers))
                with torch.no_grad():
                    x=data[0]['input_ids'];a=model(x,use_cache=True)
                    token=torch.ones((1,1),dtype=torch.long)
                    step=model(token,past_key_values=a.past_key_values,use_cache=True).logits
                    full=model(torch.cat((x,token),dim=1),use_cache=False).logits[:,-1:]
                    torch.testing.assert_close(step,full,atol=.025,rtol=.03)
                self.assertEqual(model.model.layers[0].self_attn.o_proj.out_features,64)
                for row in result['layers']:
                    self.assertLessEqual(row['block_probe_relative_squared_error'],min(v['block_error'] for v in row['joint_candidates'])+1e-9)
                    pairs={(v['score_dim'],v['value_dim']) for v in row['joint_candidates']}
                    self.assertTrue(any(q!=v for q,v in pairs))

    def test_joint_commit_precedes_next_layer_capture(self):
        from unittest.mock import patch
        from methods.stripv14 import progressive
        from methods.stripv14.layers import ReducedMLP
        model=make().bfloat16();events=[];seen=[]
        original=progressive.capture
        def traced(*args,**kwargs):
            if kwargs.get('indices')==[1]:
                seen.append(isinstance(model.model.layers[0].self_attn,ReducedAttention)
                    and isinstance(model.model.layers[0].mlp,ReducedMLP))
            return original(*args,**kwargs)
        with patch.object(progressive,'capture',side_effect=traced):
            result=compress(model,guide(),CompressionSettings(savings=.3,min_head_dim=4,
                head_alignment=4,width_alignment=8,max_positions=16),progress=events.append)
        self.assertEqual(seen,[True])
        commits=[(i,e['layer']) for i,e in enumerate(events) if e['event']=='commit_joint_layer']
        captures=[(i,e['layer']) for i,e in enumerate(events) if e['event']=='capture_progressive_layer']
        self.assertLess(commits[0][0],captures[1][0])
        for row in result['layers']:
            self.assertEqual(row['validation_probe_examples'],1)
            self.assertLessEqual(row['block_probe_relative_squared_error'],row['best_unrefitted_block_error']+1e-9)
        # Explicit legacy mode remains separately runnable for method ablation.
        old=compress(make().bfloat16(),guide(),CompressionSettings(savings=.3,joint_progressive=False,
            min_head_dim=4,head_alignment=4,min_deu_rank=2,width_alignment=8,max_positions=16))
        self.assertEqual(old['source_deus']['removed'],round(.3*old['source_deus']['original']))

    def test_unequal_value_dimension_and_padding(self):
        model=make('qwen3',1);data=guide();record=capture(model,data,max_positions=16)[0]
        source=model.model.layers[0].self_attn;specs=deu_specs(source,record,0)
        for s in specs:
            if s['projection'] in 'vo':s['keep']=list(range(8))
        module,_=compile_attention(source,record,specs,alignment=2,min_dim=2,couple=False,temperature=False)
        model.model.layers[0].self_attn=module
        self.assertEqual(module.head_dim,16);self.assertEqual(module.value_dim,8)
        ids=torch.tensor([[0,0,3,4,5],[1,2,3,4,5]])
        out=model(ids,attention_mask=ids.ne(0).long()).logits
        self.assertTrue(torch.isfinite(out).all())

    def test_checkpoint_roundtrip(self):
        model=make().bfloat16();data=guide()
        result=compress(model,data,CompressionSettings(savings=.3,head_alignment=4,min_head_dim=4,
            min_deu_rank=2,width_alignment=8,max_positions=16,refresh_calibration=False))
        with tempfile.TemporaryDirectory() as tmp:
            save_student(model,tmp);loaded=load_student(tmp)
            with torch.no_grad():a=model(data[0]['input_ids']).logits;b=loaded(data[0]['input_ids']).logits
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertIs(loaded.get_input_embeddings().weight,loaded.get_output_embeddings().weight)
            self.assertEqual(result['after']['total_bytes'],sum_unique(loaded))

    def test_qwen_query_width_differs_from_residual(self):
        cfg=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=256,num_hidden_layers=1,
            num_attention_heads=4,num_key_value_heads=2,head_dim=32,max_position_embeddings=64,tie_word_embeddings=True)
        cfg._attn_implementation='sdpa';model=Qwen3ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)
        before=model.model.embed_tokens.weight.detach().clone()
        result=compress(model,guide(),CompressionSettings(savings=.3,min_head_dim=4,head_alignment=4,
            min_deu_rank=2,width_alignment=8,max_positions=16,refresh_calibration=False))
        a=model.model.layers[0].self_attn
        self.assertEqual(a.q_proj.out_features,4*a.head_dim)
        self.assertEqual(a.o_proj.out_features,64)
        self.assertTrue(torch.equal(before,model.model.embed_tokens.weight))
        self.assertTrue(torch.isfinite(model(torch.ones((1,5),dtype=torch.long)).logits).all())
        self.assertGreaterEqual(result['actual_savings'],.3)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_padding_and_cached_chunk(self):
        model=make('qwen3',1).bfloat16().cuda();data=guide()
        compress(model,data,CompressionSettings(savings=.3,head_alignment=8,min_head_dim=8,
            min_deu_rank=2,width_alignment=8,max_positions=16,refresh_calibration=False,require_fused=True))
        ids=torch.tensor([[0,0,3,4],[0,5,6,7]],device='cuda');mask=ids.ne(0).long()
        extra=torch.tensor([[2,8],[5,9]],device='cuda')
        with torch.no_grad():
            first=model(ids,attention_mask=mask,use_cache=True)
            extended=torch.cat((mask,torch.ones_like(extra)),1)
            cached=model(extra,attention_mask=extended,past_key_values=first.past_key_values,use_cache=True).logits
            full=model(torch.cat((ids,extra),1),attention_mask=extended,use_cache=False).logits[:,-2:]
        torch.testing.assert_close(cached,full,atol=.04,rtol=.04)
        self.assertTrue(model.model.layers[0].self_attn.backend_counts)
        self.assertNotIn('math',model.model.layers[0].self_attn.backend_counts)

    def test_sliding_window_cached_chunk(self):
        c=MistralConfig(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=1,
            num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=64,sliding_window=4)
        c._attn_implementation='sdpa';model=MistralForCausalLM(c).eval().requires_grad_(False)
        data=guide();record=capture(model,data,max_positions=16)[0]
        source=model.model.layers[0].self_attn;specs=deu_specs(source,record,0)
        model.model.layers[0].self_attn,_=compile_attention(source,record,specs,alignment=2,min_dim=2,temperature=False)
        x=data[0]['input_ids'][:,:9];extra=torch.tensor([[2,7]])
        with torch.no_grad():
            first=model(x,use_cache=True)
            step=model(extra,past_key_values=first.past_key_values,use_cache=True).logits
            full=model(torch.cat((x,extra),1),use_cache=False).logits[:,-2:]
        torch.testing.assert_close(step,full,atol=2e-5,rtol=2e-4)

    def test_invalid_budget_and_siqa_rendering(self):
        with self.assertRaises(ValueError):CompressionSettings(savings=1).validate()
        with self.assertRaises(ValueError):CompressionSettings(head_alignment=3).validate()
        self.assertEqual(siqa_choices(dict(answerA='one',answerB='two',answerC='three')),['one','two','three'])
        model=make().bfloat16()
        with self.assertRaises(ValueError):compress(model,guide(),CompressionSettings(savings=.99,max_positions=8))


def sum_unique(model):
    from methods.stripv11.stripv11_layers import tensor_bytes
    return tensor_bytes(model)

if __name__=='__main__':unittest.main(verbosity=2)
