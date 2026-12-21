"""Exact-byte references, genuine soft penalties, adaptive counts and reload."""
import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from tests.test_stripv15_1 import model,guide
from methods.stripv15_4.data import positions
from methods.stripv15_4.scoring import decompose,teacher_statistics,score_all
from methods.stripv15_4.allocation import reference_budget,penalty,allocate
from methods.stripv15_4.runtime import Settings,compress,restore_checkpoint,nonpersistent_buffers

class SoftBoundTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(11)
    def test_target_conversion_and_exact_byte_preserving_transfers(self):
        d=2560;m=9728;before=8044936448
        for bits in (1,2):
            group=64*bits//8+4
            table=np.array([6*d*(m-k)+2*k*40*group+d*((k+63)//64)*group+4*k for k in range(m+1)])
            references=[reference_budget([table]*36,before,r)[0] for r in (.2,.3,.4,.5)]
            self.assertEqual([r['reference_count'] for r in references],[3216,4822,6427,8033] if bits==1 else [3453,5178,6903,8628])
            self.assertTrue(all(a['center']<b['center'] for a,b in zip(references,references[1:])))
            for ref in references:
                k=ref['reference_count'];self.assertLess(ref['lower'],ref['center']);self.assertLess(ref['center'],ref['upper'])
                self.assertEqual(table[k-64]+table[k+64],2*table[k])
    def test_soft_penalty_zero_inside_positive_outside_and_not_a_clamp(self):
        ref=dict(lower=.25,upper=.45,half_width=.1);widths=[1000,1000]
        self.assertEqual(penalty([300,400],widths,ref),0)
        self.assertGreater(penalty([100,600],widths,ref),0)
        self.assertGreater(penalty([0,1000],widths,ref),penalty([100,600],widths,ref))
    def test_adaptive_solver_reduces_objective_at_fixed_bytes(self):
        m=4096;table=1_000_000-np.arange(m+1)*100;before=2_000_000
        scores=[dict(score=torch.tensor(np.r_[np.zeros(3000),np.ones(m-3000)]/m,dtype=torch.float64),base=torch.zeros(m)),dict(score=torch.ones(m,dtype=torch.float64)/m,base=torch.zeros(m))]
        settings=Settings(.2);members,orders,plan,curve=allocate(scores,[table,table],before,settings)
        self.assertNotEqual(plan['counts'][0],plan['counts'][1]);self.assertLess(plan['final_objective'],plan['initial_objective'])
        for step in plan['transfers']:self.assertEqual(step['bytes'],plan['reference']['budget_bytes'])
        self.assertEqual(sum(map(len,members)),sum(plan['seed_counts']))
        self.assertTrue(all(b['objective']<a['objective'] for a,b in zip(plan['transfers'],plan['transfers'][1:])))
    def test_packed_budget_native_rope_and_checkpoint_roundtrip(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);m=model();m.model.rotary_emb=Qwen3RotaryEmbedding(m.config)
            protected={k:v.clone() for k,v in m.state_dict().items() if '.mlp.' not in k}
            g=guide();g.position_samples=[positions(labels,j) for j,(_,labels,_) in enumerate(g.records)]
            fs=decompose(m,root/'svd',4);teacher=teacher_statistics(m,g,fs,root/'teacher');scores,_=score_all(m,g,fs,teacher,root/'teacher',root/'scores',1)
            result=compress(m,g,fs,scores,teacher,Settings(.3,tolerance=.03,repair_rounds=1,accepts_per_round=1,candidate_layers=2,finalists=2))
            self.assertEqual(result['after']['total_bytes'],result['allocation']['reference']['budget_bytes'])
            self.assertGreaterEqual(result['actual_savings'],.3);self.assertLessEqual(result['actual_savings'],.33)
            self.assertLessEqual(result['final_kl'],result['initial_kl']+1e-7)
            self.assertLessEqual(result['final_regularized_kl'],result['initial_regularized_kl']+1e-9)
            for name,value in protected.items():torch.testing.assert_close(value,m.state_dict()[name],rtol=0,atol=0)
            checkpoint=root/'model.pt';torch.save(dict(model_config=m.config.to_dict(),state_dict=m.state_dict(),bits=1,nonpersistent_buffers=nonpersistent_buffers(m)),checkpoint)
            restored=restore_checkpoint(checkpoint);torch.testing.assert_close(m(g.records[0][0]).logits,restored(g.records[0][0]).logits,rtol=0,atol=0)
            self.assertEqual(restored.model.rotary_emb.inv_freq.dtype,torch.float32)
    def test_invalid_and_infeasible_reference(self):
        with self.assertRaises(ValueError):reference_budget([np.array([10,9]),np.array([10,8])],20,.5)
        with self.assertRaises(ValueError):Settings(.2,alpha=0).validate()
        with self.assertRaises(ValueError):Settings(.2,eta=-1).validate()
if __name__=='__main__':unittest.main()
