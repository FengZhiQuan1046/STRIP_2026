"""Full-width packed mixed precision: bytes, forward, CUDA kernel, cache and checkpoints."""
import sys,unittest,tempfile,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from test_stripv14 import make,guide
from methods.stripv14.runtime import compress, CompressionSettings
from methods.stripv14.mixed import MixedRowsLinear, NAMES
from methods.stripv14.checkpoint import save_student, load_student
from methods.stripv11.stripv11_layers import tensor_bytes


class MixedTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42)

    def test_row_order_bias_and_packed_bytes(self):
        source=torch.nn.Linear(64,12,bias=True).bfloat16()
        mixed=MixedRowsLinear(source,[1,4,7],group_size=64)
        x=torch.randn(2,3,64).bfloat16();weight=source.weight.detach().clone()
        weight[[1,4,7]]=mixed.int4.weight(torch.bfloat16)
        torch.testing.assert_close(mixed(x),torch.nn.functional.linear(x,weight,source.bias),rtol=.02,atol=.008)
        self.assertEqual(tensor_bytes(source)-tensor_bytes(mixed),3*(128-36-8))
        torch.testing.assert_close(mixed.bf16_weight,source.weight[[0,2,3,5,6,8,9,10,11]],rtol=0,atol=0)

    def test_all_budgets_shapes_cache_and_selection(self):
        for rho in (.2,.3,.4,.5):
            with self.subTest(rho=rho):
                model=make().bfloat16();data=guide();original=copy.deepcopy(model)
                b=compress(model,data,CompressionSettings(savings=rho,mixed_precision=True,max_positions=16))
                self.assertGreaterEqual(b['actual_savings'],rho)
                self.assertLessEqual(b['actual_savings'],rho+.005)
                self.assertEqual(b['after']['total_bytes'],tensor_bytes(model))
                self.assertTrue(b['attention_dimensions_preserved'] and b['mlp_dimensions_preserved'])
                self.assertEqual(b['source_deus']['removed'],0)
                for i,l in enumerate(model.model.layers):
                    for name in NAMES:
                        self.assertEqual(l.get_submodule(name).out_features,original.model.layers[i].get_submodule(name).out_features)
                        self.assertEqual(l.get_submodule(name).in_features,original.model.layers[i].get_submodule(name).in_features)
                    row=b['layers'][i]
                    self.assertLessEqual(row['block_probe_relative_squared_error'],min(c['block_error'] for c in row['joint_candidates_mixed'])+1e-9)
                with torch.no_grad():
                    ids=data[0]['input_ids'];first=model(ids,use_cache=True)
                    token=torch.ones((1,1),dtype=torch.long)
                    cached=model(token,past_key_values=first.past_key_values,use_cache=True).logits
                    full=model(torch.cat((ids,token),1),use_cache=False).logits[:,-1:]
                    torch.testing.assert_close(cached,full,rtol=.03,atol=.03)

    def test_checkpoint_and_scale_dtypes(self):
        model=make().bfloat16();data=guide()
        compress(model,data,CompressionSettings(savings=.4,mixed_precision=True,max_positions=16))
        with tempfile.TemporaryDirectory() as d:
            save_student(model,d);loaded=load_student(d)
            with torch.no_grad():torch.testing.assert_close(model(data[0]['input_ids']).logits,loaded(data[0]['input_ids']).logits,rtol=0,atol=0)
            self.assertEqual(tensor_bytes(model),tensor_bytes(loaded))
            for module in loaded.modules():
                if isinstance(module,MixedRowsLinear):
                    self.assertEqual(module.int4.packed.dtype,torch.uint8)
                    self.assertEqual(module.int4.scales.dtype,torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_fused_cuda_matches_reference(self):
        source=torch.nn.Linear(128,64,bias=True,device='cuda',dtype=torch.bfloat16)
        fast=MixedRowsLinear(source,list(range(0,64,3)),group_size=64)
        ref=copy.deepcopy(fast);ref.fused=False
        x=torch.randn(2,17,128,device='cuda',dtype=torch.bfloat16)
        torch.testing.assert_close(fast(x),ref(x),rtol=.02,atol=.015)

if __name__=='__main__':unittest.main(verbosity=2)
