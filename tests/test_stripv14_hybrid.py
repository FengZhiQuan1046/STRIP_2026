"""Hybrid actual forwards, measured bytes, attention precision, caches and reload."""
import unittest,tempfile,copy
import torch
from test_stripv14 import make,guide
from methods.stripv14.runtime import compress, CompressionSettings
from methods.stripv14.hybrid import HybridMLP, savings_table
from methods.stripv14.checkpoint import save_student, load_student
from methods.stripv11.stripv11_layers import PackedW4Linear, tensor_bytes


class HybridTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42)

    def settings(self,rho):return CompressionSettings(savings=rho,hybrid_precision=True,min_head_dim=4,
        head_alignment=4,max_positions=16,probe_examples=2)

    def test_branch_storage_and_endpoints(self):
        source=make().bfloat16().model.layers[0].mlp
        table=savings_table(source,64);x=torch.randn(2,5,64).bfloat16()
        for n in (0,1,63,64,65,128,255,256):
            module=HybridMLP(source,list(range(n)))
            self.assertEqual(tensor_bytes(source)-tensor_bytes(module),table[n])
            self.assertEqual(module(x).shape,x.shape)
            self.assertTrue(torch.isfinite(module(x)).all())
            if n==0:torch.testing.assert_close(module(x),source(x),rtol=0,atol=0)

    def test_global_budgets_cache_and_precision(self):
        for rho in (.2,.3,.4,.5):
            with self.subTest(rho=rho):
                model=make().bfloat16();data=guide();events=[]
                b=compress(model,data,self.settings(rho),progress=events.append)
                self.assertEqual(b['algorithm'],'hybrid_output_error_teacher_kl_v3')
                self.assertGreaterEqual(b['actual_savings'],rho)
                self.assertLessEqual(b['actual_savings'],rho+.005)
                self.assertEqual(b['after']['total_bytes'],tensor_bytes(model))
                for layer in model.model.layers:
                    self.assertFalse(any(isinstance(m,PackedW4Linear) for m in layer.self_attn.modules()))
                    self.assertEqual(layer.self_attn.o_proj.out_features,64)
                for row in b['layers']:
                    self.assertEqual(row['mlp_width'],256)
                    self.assertEqual(row['attention_weight_bits'],16)
                    self.assertGreater(row['candidate_count'],0)
                commits=[i for i,e in enumerate(events) if e['event']=='commit_hybrid_layer']
                captures=[i for i,e in enumerate(events) if e['event']=='capture_progressive_hybrid_layer']
                self.assertLess(commits[0],captures[1])
                with torch.no_grad():
                    ids=data[0]['input_ids'];first=model(ids,use_cache=True);token=torch.ones((1,1),dtype=torch.long)
                    cached=model(token,past_key_values=first.past_key_values,use_cache=True).logits
                    full=model(torch.cat((ids,token),1),use_cache=False).logits[:,-1:]
                    torch.testing.assert_close(cached,full,rtol=.03,atol=.03)

    def test_checkpoint(self):
        model=make().bfloat16();data=guide();compress(model,data,self.settings(.4))
        with tempfile.TemporaryDirectory() as d:
            save_student(model,d);loaded=load_student(d)
            self.assertEqual(tensor_bytes(model),tensor_bytes(loaded))
            with torch.no_grad():torch.testing.assert_close(model(data[0]['input_ids']).logits,loaded(data[0]['input_ids']).logits,rtol=0,atol=0)
            for module in loaded.modules():
                if isinstance(module,PackedW4Linear):self.assertEqual(module.scales.dtype,torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_fused_model(self):
        model=make().bfloat16().cuda();data=guide();compress(model,data,self.settings(.4))
        ids=data[0]['input_ids'].cuda()
        with torch.no_grad():fast=model(ids).logits
        for m in model.modules():
            if isinstance(m,HybridMLP):m.fused=False
        with torch.no_grad():ref=model(ids).logits
        torch.testing.assert_close(fast,ref,rtol=.03,atol=.03)

if __name__=='__main__':unittest.main(verbosity=2)
