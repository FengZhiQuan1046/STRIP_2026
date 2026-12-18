"""Mixed choice counts, whole-question probe splits, and native ARC variable options."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from datasets import Dataset
from transformers import AutoTokenizer
from test_stripv14 import make
from methods.stripv14.gisp_obqa import Guide
from methods.stripv14.gisp_data import native_records
from methods.stripv14.calibration import capture, split_probes
from methods.stripv14.hybrid_policy import semantic_reference, semantic_damage
from methods.stripv14.evaluation import CACHE


class GispGroupTests(unittest.TestCase):
    def make_guide(self):
        records=[];metadata=[];group=0
        for _ in range(2):
            for task,n in [('boolq',2),('siqa',3),('arcc',4),('arce',5)]:
                for j in range(n):
                    ids=torch.randint(1,128,(1,12));labels=ids.clone();labels[:,:8]=-100
                    records.append((ids,labels,j==n-1));metadata.append(dict(dataset=task,option_group=group,option_index=j,option_count=n,is_positive=j==n-1))
                group+=1
        return Guide(records,metadata)

    def test_two_three_four_five_choices_remain_whole_and_score(self):
        torch.manual_seed(42);model=make().bfloat16();guide=self.make_guide()
        record=capture(model,guide,indices=[0],max_positions=1,probes=28)[0]
        selection,info=split_probes(record)
        self.assertEqual(set(info['fit_datasets']),{'boolq','siqa','arcc','arce'})
        self.assertEqual(info['fit_datasets'],info['selection_datasets'])
        a={p['option_group'] for p in record['fit_probes']};b={p['option_group'] for p in selection['probes']}
        self.assertFalse(a&b)
        reference=semantic_reference(model,0,selection);self.assertTrue(reference['choice'])
        self.assertLess(semantic_damage(model,0,selection,reference)['teacher_response_kl'],1e-7)
        short=capture(model,guide,indices=[0],max_positions=1,probes=18)[0]
        groups={}
        for p in short['probes']:groups.setdefault(p['option_group'],[]).append(p)
        self.assertTrue(all(len(g)==g[0]['option_count'] for g in groups.values()))

    def test_native_arc_three_and_five_option_groups(self):
        tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        docs=[dict(id=str(n),question='Which answer is correct?',choices=dict(text=['answer '+str(i) for i in range(n)],label=[str(i) for i in range(n)]),answerKey=str(n-1)) for n in (3,5)]
        dataset=Dataset.from_list(docs)
        task=SimpleNamespace(dataset={'train':dataset,'validation':dataset},config=SimpleNamespace(dataset_path='allenai/ai2_arc',dataset_name='ARC-Challenge'))
        with patch('methods.stripv14.gisp_data.task_for',return_value=task):
            records,_,groups,m=native_records('arcc',tok,100000,0)
        self.assertEqual(sorted(g['option_count'] for g in groups),[3,5]);self.assertEqual(len(records),8)
        self.assertEqual(m['label_mismatches'],0)


if __name__=='__main__':unittest.main(verbosity=2)
