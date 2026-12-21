"""Exact selected-zero/complement-identity and invalid-mask atomicity checks."""
import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from tests.test_stripv15_1 import model
from methods.stripv15_1_zero.runtime import apply_zero,select_parameter_fraction
from methods.stripv11.stripv11_layers import tensor_bytes

class ZeroTests(unittest.TestCase):
    def test_parameter_fraction_allocation_and_ranked_subsets(self):
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as tmp:
            base=model();original=[]
            for i,count in enumerate((110,115)):
                score=np.random.default_rng(i).random(128).astype(np.float32)
                ids=np.argsort(score,kind='stable')[:count].tolist()
                original.append(dict(layer=i,indices=ids))
                np.savez_compressed(Path(tmp)/f'layer_{i}.npz',score=score,indices=np.asarray(ids))
            for target in (.2,.3,.4,.5):
                memberships,selection=select_parameter_fraction(base,original,tmp,target)
                second,again=select_parameter_fraction(base,original,tmp,target)
                self.assertEqual(memberships,second)
                selected=selection['selected_whole_model_weight_fraction']
                self.assertGreaterEqual(selected,target)
                self.assertLess(selected-target,selection['rounding_tolerance_fraction'])
                for row,source in zip(memberships,original):
                    self.assertTrue(set(row['indices'])<=set(source['indices']))
                    score=np.load(Path(tmp)/f"layer_{row['layer']}.npz")['score']
                    expected=set(np.argsort(score,kind='stable')[:len(row['indices'])].tolist())
                    self.assertEqual(set(row['indices']),expected)
                zeroed=model();budget=apply_zero(zeroed,memberships)
                self.assertEqual(budget['selected_weight_count'],selection['selected_weight_count'])
                self.assertEqual(budget['selected_whole_model_weight_fraction'],selected)

    def test_exact_mask_and_unchanged_complement(self):
        torch.manual_seed(7);base=model()
        original={k:v.clone() for k,v in base.state_dict().items()};before=tensor_bytes(base)
        masks=[dict(layer=0,indices=[1,5,63,64,100]),dict(layer=1,indices=[0,127])]
        budget=apply_zero(base,masks)
        self.assertEqual(before,tensor_bytes(base));self.assertEqual(budget['actual_registered_storage_saving'],0.)
        self.assertEqual(budget['selected_weight_count'],7*3*32)
        for name,after in base.state_dict().items():
            if '.mlp.' not in name:self.assertTrue(torch.equal(after,original[name]));continue
            layer=int(name.split('.')[2]);ids=masks[layer]['indices'];axis=1 if 'down_proj' in name else 0
            high=[j for j in range(128) if j not in ids]
            self.assertEqual(int(after.index_select(axis,torch.tensor(ids)).count_nonzero()),0)
            self.assertTrue(torch.equal(after.index_select(axis,torch.tensor(high)),original[name].index_select(axis,torch.tensor(high))))
        self.assertTrue(torch.isfinite(base(torch.randint(1,64,(1,8))).logits).all())
        again=apply_zero(base,list(reversed(masks)))
        self.assertEqual(again['new_zero_weight_count'],0)
        self.assertEqual(again['membership_sha256'],budget['membership_sha256'])

    def test_invalid_memberships_do_not_partially_mutate(self):
        base=model();original={k:v.clone() for k,v in base.state_dict().items()}
        for masks in ([dict(layer=0,indices=[1])],
                      [dict(layer=0,indices=[1]),dict(layer=1,indices=[128])],
                      [dict(layer=0,indices=[1]),dict(layer=1,indices=[2,2])]):
            with self.assertRaises(ValueError):apply_zero(base,masks)
            for name,value in original.items():self.assertTrue(torch.equal(value,base.state_dict()[name]))

if __name__=='__main__':unittest.main()
