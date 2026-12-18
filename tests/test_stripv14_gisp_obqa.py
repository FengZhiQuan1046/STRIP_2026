"""GISP native-builder tensor parity, all-option consumption and exact prefix-cache replay."""
import unittest,copy
import torch
from transformers import AutoTokenizer
from test_stripv14 import make
from methods.stripv14.gisp_obqa import builder, prepare, Guide
from methods.stripv14.calibration import capture
from methods.stripv14.evaluation import CACHE


class GispObqaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
        if cls.tok.pad_token_id is None:cls.tok.pad_token=cls.tok.eos_token
        cls.guide,_,_,cls.manifest=prepare(cls.tok,max_tokens=2048,search_size=2,verify_size=2)

    def test_unmodified_builder_tensor_parity(self):
        native,_,used=builder()['get_openbookqa'](2048,0,self.tok)
        self.assertEqual(used,self.manifest['used_tokens']);self.assertEqual(len(native),len(self.guide))
        for expected,actual,batch in zip(native,self.guide.records,self.guide):
            torch.testing.assert_close(expected[0],actual[0],rtol=0,atol=0)
            torch.testing.assert_close(expected[1],actual[1],rtol=0,atol=0)
            self.assertEqual(expected[2],actual[2]);torch.testing.assert_close(batch['input_ids'],actual[0],rtol=0,atol=0)
        self.assertEqual(self.manifest['positive_sequences']*3,self.manifest['negative_sequences'])

    def test_all_options_and_cached_prefix_equal_full_model(self):
        torch.manual_seed(42);model=make().bfloat16()
        records=[]
        for ids,labels,pos in self.guide.records[:8]:
            records.append((ids%127+1,torch.where(labels==-100,labels,labels%127+1),pos))
        guide=Guide(records)
        first=capture(model,guide,max_positions=1,probes=2)
        self.assertEqual(len(first[0]['x']),8)  # No early stop at max_positions=1.
        self.assertEqual(guide.cache_layer,0)
        model.model.layers[0].self_attn.q_proj.weight.mul_(.9)
        guide.advance(model,0)
        cached=capture(model,guide,indices=[1],max_positions=8,probes=2)[1]
        full=capture(model,list(guide),indices=[1],max_positions=8,probes=2)[1]
        for k in ('x','h','z','mlp_y'):torch.testing.assert_close(cached[k],full[k],rtol=0,atol=0)
        for a,b in zip(cached['probes'],full['probes']):torch.testing.assert_close(a['target'],b['target'],rtol=0,atol=0)

    def test_native_guide_hybrid_end_to_end(self):
        from methods.stripv14.runtime import compress, CompressionSettings
        torch.manual_seed(42);model=make().bfloat16();records=[]
        for ids,labels,pos in self.guide.records[:8]:
            records.append((ids%127+1,torch.where(labels==-100,labels,labels%127+1),pos))
        guide=Guide(records)
        b=compress(model,guide,CompressionSettings(savings=.3,hybrid_precision=True,min_head_dim=4,
            head_alignment=4,max_positions=1,probe_examples=2))
        self.assertTrue(b['budget_met']);self.assertIsNone(guide.cache_layer)
        self.assertEqual(guide.prefix_inputs,[])
        self.assertTrue(torch.isfinite(model(records[0][0]).logits).all())

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_dynamic_kernels_against_reference(self):
        from methods.stripv11.stripv11_layers import PackedW4Linear
        from mlp_baselines import W8Linear
        from accel.v14_w4a16 import linear
        torch.manual_seed(42);w=torch.randn(35,130,device='cuda',dtype=torch.bfloat16)
        q4=PackedW4Linear(w);q8=W8Linear(w)
        for m in (1,7,16,39,81):
            x=torch.randn(m,130,device='cuda',dtype=torch.bfloat16)
            torch.testing.assert_close(linear(x,q4.packed,q4.scales,130,64,4),q4(x),rtol=.025,atol=.04)
            torch.testing.assert_close(linear(x,q8.codes,q8.scales,130,64,8),q8(x),rtol=.025,atol=.04)

if __name__=='__main__':unittest.main(verbosity=2)
