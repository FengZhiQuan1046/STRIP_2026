"""Binary DEU perturbations, exact storage boundaries and checkpoint roundtrip."""
import tempfile,unittest
from pathlib import Path
import torch
from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import tensor_bytes
from methods.stripv15.runtime import savings_table
from methods.stripv15_1.deu import decompose,teacher_statistics,channel_scores
from methods.stripv15_1.runtime import Settings,compress,MixedMLP151,restore_checkpoint
from tests.test_stripv15_1 import model,guide
from run_stripv15_1 import cpu_state_dict,save_checkpoint

class BinaryTests(unittest.TestCase):
    def test_binary_storage_at_down_group_boundaries(self):
        source=model().model.layers[0].mlp;table=savings_table(source,bits=1)
        for count in (0,1,63,64,65,127,128):
            candidate=MixedMLP151(source,list(range(count)),bits=1) if count else source
            self.assertEqual(tensor_bytes(source)-tensor_bytes(candidate),table[count]-4*count)
        weight=torch.randn(3,64).bfloat16();q=PackedLowBitLinear(weight,1)
        expected=torch.where(weight>=0,1.,-1.)*weight.float().abs().mean(1,keepdim=True)
        torch.testing.assert_close(q.weight(),expected)
        self.assertEqual(q.packed.numel(),weight.numel()//8)

    def test_binary_score_matches_actual_channel_perturbations(self):
        torch.manual_seed(5);source=model().model.layers[0].mlp;x=torch.randn(4,32).bfloat16()
        gradient=torch.randn(4,32);u=torch.linalg.qr(torch.randn(32,4))[0];r=torch.tensor([1.,2.,3.,4.]);r=r/r.sum()
        _,actual=channel_scores(source,dict(mlp_x=x),dict(u=u),dict(gradients=gradient,relevance=r),bits=1)
        z=(source.act_fn(source.gate_proj(x))*source.up_proj(x)).float()
        qg=PackedLowBitLinear(source.gate_proj.weight,1).weight(x.dtype)
        qu=PackedLowBitLinear(source.up_proj.weight,1).weight(x.dtype)
        zq=(source.act_fn(torch.nn.functional.linear(x,qg))*torch.nn.functional.linear(x,qu)).float()
        d=source.down_proj.weight.float();dq=PackedLowBitLinear(source.down_proj.weight,1).weight(x.dtype).float()
        expected=[]
        for j in range(128):
            delta=z[:,j,None]*d[:,j]-zq[:,j,None]*dq[:,j]
            expected.append(delta.square().sum(-1).mean()+32*((delta@u).square()*r).sum(-1).mean()
                +((gradient*delta).sum(-1).square()/gradient.square().sum(-1)).mean())
        torch.testing.assert_close(actual['score'],torch.stack(expected),rtol=2e-4,atol=1e-7)

    def test_binary_sweep_and_checkpoint(self):
        torch.set_num_threads(2)
        for ratio in (.2,.3,.4,.5):
            with self.subTest(ratio=ratio),tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(4);base=model();g=guide();original={k:v.clone() for k,v in base.state_dict().items() if '.mlp.' not in k}
                factors=decompose(base,Path(tmp)/'svd',rank=4);statistics,teacher=teacher_statistics(base,g,factors)
                result=compress(base,g,factors,statistics,teacher,Settings(ratio,bits=1))
                self.assertGreaterEqual(result['actual_savings'],ratio);self.assertLessEqual(result['actual_savings'],ratio+.005)
                self.assertEqual(result['algorithm'],'mlp_channel_int1_deu_dataset_kl_v1')
                for key,value in original.items():self.assertTrue(torch.equal(value,base.state_dict()[key]))
                self.assertTrue(all(m.bits==1 for m in base.modules() if isinstance(m,PackedLowBitLinear)))
                path=Path(tmp)/'model.pt'
                save_checkpoint(path,dict(bits=1,group_size=64,model_config=base.config.to_dict(),state_dict=cpu_state_dict(base)))
                restored=restore_checkpoint(path);ids=torch.randint(1,64,(1,8))
                torch.testing.assert_close(base(ids).logits,restored(ids).logits,rtol=0,atol=0)

if __name__=='__main__':unittest.main()
