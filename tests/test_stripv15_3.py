"""Layer-mean normalization, fallbacks and unchanged packed-model policy."""
import tempfile,unittest
from pathlib import Path
import torch
from tests.test_stripv15_1 import model,guide
from methods.stripv15_3.data import positions
from methods.stripv15_3.scoring import normalize_scores,decompose,teacher_statistics,score_all
from methods.stripv15_3.runtime import Settings,compress,restore_checkpoint,nonpersistent_buffers,algorithm

def row(task,deu):
    return dict(task=torch.tensor(task,dtype=torch.float64),deu=torch.tensor(deu,dtype=torch.float64),base=torch.zeros(len(task),dtype=torch.float64),relevance=torch.ones(1))

class V153Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(11)
    def test_normalization_and_independent_layer_scale_invariance(self):
        raw=[row([0,1,2],[2,2,2]),row([1000,2000,3000],[0,10,20])]
        first,metadata=normalize_scores(raw)
        for result in first:
            self.assertAlmostEqual(float(result['task_layer_normalized'].mean()),1.)
            self.assertAlmostEqual(float(result['deu_layer_normalized'].mean()),1.)
        self.assertAlmostEqual(sum(float(r['score'].sum()) for r in first),2.)
        scaled=[dict(r) for r in raw];scaled[0]['task']=raw[0]['task']*100;scaled[1]['deu']=raw[1]['deu']*.001
        second,_=normalize_scores(scaled)
        for a,b in zip(first,second):torch.testing.assert_close(a['score'],b['score'],rtol=1e-14,atol=1e-14)
        self.assertNotIn('score',raw[0]);self.assertEqual(metadata['layer_means'][1]['task'],2000.)
    def test_global_low_scores_do_not_force_equal_layer_counts(self):
        scores,_=normalize_scores([row([0,0,3],[0,0,3]),row([1,1,1],[1,1,1])])
        ordered=sorted((float(s),i,j) for i,r in enumerate(scores) for j,s in enumerate(r['score']))
        self.assertEqual([(i,j) for _,i,j in ordered[:2]],[(0,0),(0,1)])
    def test_zero_invalid_and_denominator_floor(self):
        result,meta=normalize_scores([row([0,0],[1,3])]);self.assertTrue(meta['zero_task']);self.assertAlmostEqual(float(result[0]['score'].sum()),1.)
        result,meta=normalize_scores([row([0,0],[1e-32,1e-32])]);self.assertTrue(meta['layer_flags'][0]['deu']['floor_applied']);self.assertTrue(torch.isfinite(result[0]['score']).all())
        for raw in ([row([0,0],[0,0])],[row([-1,2],[1,2])],[row([float('nan'),1],[1,2])]):
            with self.assertRaises(ValueError):normalize_scores(raw)
    def test_normalized_scores_through_compression_and_native_reload(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);m=model();m.model.rotary_emb=Qwen3RotaryEmbedding(m.config)
            protected={k:v.clone() for k,v in m.state_dict().items() if '.mlp.' not in k}
            g=guide();g.position_samples=[positions(labels,j) for j,(_,labels,_) in enumerate(g.records)]
            f=decompose(m,root/'svd',4);teacher=teacher_statistics(m,g,f,root/'teacher')
            scores,normalizers=score_all(m,g,f,teacher,root/'teacher',root/'scores',1)
            result=compress(m,g,f,scores,teacher,Settings(.3,tolerance=.03,block=4,candidate_layers=2,finalists=2,repair_rounds=1,accepts_per_round=1))
            self.assertEqual(result['algorithm'],algorithm(1));self.assertGreaterEqual(result['actual_savings'],.3);self.assertLessEqual(result['actual_savings'],.33)
            self.assertLessEqual(result['final_kl'],result['initial_kl']+1e-12)
            for name,tensor in protected.items():self.assertTrue(torch.equal(tensor,m.state_dict()[name]))
            checkpoint=root/'model.pt';torch.save(dict(model_config=m.config.to_dict(),bits=1,state_dict=m.state_dict(),nonpersistent_buffers=nonpersistent_buffers(m)),checkpoint)
            restored=restore_checkpoint(checkpoint);ids=g.records[0][0]
            torch.testing.assert_close(m(ids).logits,restored(ids).logits,rtol=0,atol=0)
            self.assertEqual(restored.model.rotary_emb.inv_freq.dtype,torch.float32)
if __name__=='__main__':unittest.main()
