import random
import unittest
from methods.stripv11.stripv11_budget import allocate

class BudgetTest(unittest.TestCase):
    def test_exact_half_for_all_qwen_models(self):
        for width,layers in ((9728,36),(12288,36),(17408,40)):
            allocation,meta=allocate([width]*layers,[(i+1)/layers for i in range(layers)])
            self.assertEqual(sum(allocation),width*layers//2)
            self.assertEqual(meta['actual_fraction'],.5)
            self.assertEqual(meta['assigned_bf16_channels'],meta['assigned_int4_channels'])
            self.assertGreater(len(set(allocation)),1)
            self.assertTrue(all(64<=v<=width-64 and v%64==0 for v in allocation))

    def test_uniform_and_zero_priority_caps(self):
        allocation,meta=allocate([128]*4,[0]*4,min_channels=8,group_size=8)
        self.assertEqual(allocation,[64]*4);self.assertTrue(meta['uniform_fallback'])
        allocation,_=allocate([128]*4,[1,0,0,0],min_channels=8,group_size=8)
        self.assertEqual(sum(allocation),256);self.assertEqual(allocation[0],120)

    def test_exact_integer_and_group_fallback(self):
        allocation,meta=allocate([22,24],[.1,.8],min_channels=2,group_size=8)
        self.assertEqual(sum(allocation),23);self.assertEqual(meta['allocation_unit'],1)
        with self.assertRaises(ValueError):allocate([3,4],[1,1])
        with self.assertRaises(ValueError):allocate([100,100],[-1,1])

    def test_many_heterogeneous_widths(self):
        rng=random.Random(14)
        for _ in range(150):
            widths=[2*rng.randint(4,256) for _ in range(rng.randint(2,12))]
            allocation,_=allocate(widths,[rng.random() for _ in widths],min_channels=4,group_size=16)
            self.assertEqual(sum(allocation),sum(widths)//2)
            self.assertTrue(all(1<=v<m for v,m in zip(allocation,widths)))



class RetryTest(unittest.TestCase):
    def test_retry(self):
        from methods.stripv11.stripv11_budget import retry_plans
        plans=list(retry_plans([512]*3,[1,1,1],[384,320,320],64,64))
        self.assertEqual([p[0] for p in plans],[384,256,192,128])
        for p in plans:
            self.assertEqual(sum(p),1024)
            self.assertTrue(all(64<=v<=448 and v%64==0 for v in p))
        self.assertEqual(list(retry_plans([512],[1],[256],64,64)),[[256]])

class RatioSweepTest(unittest.TestCase):
    def test_noninteger_ratios(self):
        for width,layers in [(9728,36),(12288,36),(17408,40)]:
            for fraction in [.1,.3,.7,.9]:
                plan,meta=allocate([width]*layers,[1]*layers,fraction,round_target=True)
                self.assertEqual(sum(plan),round(width*layers*fraction))
                self.assertLessEqual(abs(meta['actual_fraction']-fraction),.5/(width*layers))
                self.assertEqual(meta['requested_fraction'],fraction)

if __name__=='__main__':unittest.main(verbosity=2)
