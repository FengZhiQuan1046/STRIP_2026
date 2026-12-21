"""Global scoring equations, nonuniform exact budgets, repair and reload."""
import tempfile,unittest
from pathlib import Path
import torch
import numpy as np
from tests.test_stripv15_1 import model,guide
from methods.stripv15_2.data import positions
from methods.stripv15_2.scoring import decompose,teacher_statistics,score_all,layer_scores
from methods.stripv15_2.runtime import compress,Settings,restore_checkpoint,global_prefix,nonpersistent_buffers
from core.lowbit import PackedLowBitLinear

class V152Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(11)
    def test_complete_budget_protection_repair_reload(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);m=model();g=guide();g.position_samples=[positions(labels,j) for j,(_,labels,_) in enumerate(g.records)]
            for j,(p,t) in enumerate(g.position_samples):
                self.assertEqual(len(set(p.tolist())),min(8,t));self.assertTrue(bool((p<t).all()))
            protected={k:v.clone() for k,v in m.state_dict().items() if '.mlp.' not in k}
            f=decompose(m,root/'svd',4);teacher=teacher_statistics(m,g,f,root/'teacher')
            scores,normalizers=score_all(m,g,f,teacher,root/'teacher',root/'scores',1)
            self.assertAlmostEqual(sum(float(s['score'].sum()) for s in scores),2.)
            result=compress(m,g,f,scores,teacher,Settings(.3,tolerance=.03,block=4,candidate_layers=2,finalists=2,repair_rounds=1,accepts_per_round=1))
            self.assertGreaterEqual(result['actual_savings'],.3);self.assertLessEqual(result['actual_savings'],.33)
            self.assertLessEqual(result['final_kl'],result['initial_kl']+1e-12)
            for key,tensor in protected.items():self.assertTrue(torch.equal(tensor,m.state_dict()[key]))
            checkpoint=root/'model.pt';torch.save(dict(model_config=m.config.to_dict(),bits=1,state_dict=m.state_dict(),nonpersistent_buffers=nonpersistent_buffers(m)),checkpoint)
            restored=restore_checkpoint(checkpoint);ids=g.records[0][0]
            torch.testing.assert_close(m(ids).logits,restored(ids).logits,rtol=0,atol=0)
            self.assertTrue(all(p.grad is None for p in m.parameters()))
    def test_native_fp32_rope_legacy_and_explicit_roundtrip(self):
        from transformers import Qwen3ForCausalLM
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        with tempfile.TemporaryDirectory() as temp:
            m=model();m.model.rotary_emb=Qwen3RotaryEmbedding(m.config)
            self.assertEqual(m.model.rotary_emb.inv_freq.dtype,torch.float32)
            checkpoint=Path(temp)/'model.pt';ids=torch.arange(1,33)[None,:]
            expected=m(ids).logits
            for explicit in (False,True):
                payload=dict(model_config=m.config.to_dict(),bits=1,state_dict=m.state_dict())
                if explicit:payload['nonpersistent_buffers']=nonpersistent_buffers(m)
                torch.save(payload,checkpoint);restored=restore_checkpoint(checkpoint)
                self.assertEqual(restored.model.rotary_emb.inv_freq.dtype,torch.float32)
                torch.testing.assert_close(restored.model.rotary_emb.inv_freq,m.model.rotary_emb.inv_freq,rtol=0,atol=0)
                torch.testing.assert_close(restored(ids).logits,expected,rtol=0,atol=0)
    def test_question_score_matches_explicit_perturbation(self):
        m=model().model.layers[0].mlp;g=guide();g.position_samples=[(torch.arange(2),7) for _ in range(g.fit_count)]
        xs=[torch.randn(2,32).bfloat16() for _ in range(g.fit_count)];gs=[torch.randn(2,32) for _ in xs]
        u=torch.linalg.qr(torch.randn(32,4))[0];a=torch.tensor([1.,2.,3.,4.],dtype=torch.float64)
        record=dict(inputs=xs,gradients=gs,relevance=a);teacher=dict(questions=[0,0,1,1,2,2],fit_questions=3,weights=[1/6]*6)
        actual=layer_scores(m,g,record,dict(u=u),teacher)
        qg=PackedLowBitLinear(m.gate_proj.weight,1).weight(torch.bfloat16);qu=PackedLowBitLinear(m.up_proj.weight,1).weight(torch.bfloat16)
        dq=PackedLowBitLinear(m.down_proj.weight,1).weight(torch.bfloat16).float();d=m.down_proj.weight.float()
        expected_task=[];expected_deu=[]
        with torch.no_grad():
            for channel in (0,64,127):
                changes=[];spectral=[]
                for x,gradient in zip(xs,gs):
                    z=(m.act_fn(m.gate_proj(x))*m.up_proj(x)).float()
                    zq=(m.act_fn(torch.nn.functional.linear(x,qg))*torch.nn.functional.linear(x,qu)).float()
                    delta=z[:,channel,None]*d[:,channel]-zq[:,channel,None]*dq[:,channel]
                    changes.append((delta*gradient).sum(-1).double().sum()*3.5)
                    spectral.append(((delta@u).double().square()*a).sum(-1).mean())
                expected_task.append(torch.stack([sum(changes[j:j+2]).square() for j in range(0,6,2)]).mean())
                expected_deu.append(torch.stack(spectral).mean())
        torch.testing.assert_close(actual['task'][[0,64,127]],torch.stack(expected_task),rtol=5e-5,atol=1e-10)
        torch.testing.assert_close(actual['deu'][[0,64,127]],torch.stack(expected_deu),rtol=5e-5,atol=1e-10)
    def test_nonmonotonic_prefix_scan(self):
        scores=[dict(score=torch.tensor([0.,2.],dtype=torch.float64),base=torch.zeros(2)),dict(score=torch.tensor([1.,3.],dtype=torch.float64),base=torch.zeros(2))]
        tables=[np.array([50,30,35]),np.array([50,55,20])]
        masks,scan=global_prefix(scores,tables,100,60,.5)
        self.assertEqual(scan['prefix_count'],4);self.assertEqual(scan['initial_bytes'],55)
        self.assertEqual([len(s) for s in masks],[2,2])
if __name__=='__main__':unittest.main()
