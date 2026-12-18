"""Historical controls must not turn incompatible old predictions into new scores."""
import json,os,tempfile,unittest
from pathlib import Path
from methods.stripv14.history import collect


class HistoryTests(unittest.TestCase):
    def test_protocol_and_missing_data_are_preserved(self):
        original=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                base=dict(run='old',model='Qwen/Qwen3-4B',samples=2,accuracy=.75,
                    model_tensor_bytes=1000,evaluation_protocol='GISP local lm-eval 0.4.2; zero-shot; no chat template',
                    evaluation_batch_size=4,request_sha256='same')
                for task in ['arcc','siqa']:
                    p=Path('outputs/stripv13/Qwen3-4B')/task/'baselinebf16/old/metrics.json'
                    p.parent.mkdir(parents=True);p.write_text(json.dumps(base))
                p=Path('outputs/baselines/baseline4bit/Qwen3-4B/arcc/metrics.json')
                p.parent.mkdir(parents=True);p.write_text(json.dumps(dict(samples=2,accuracy=.99,model_tensor_bytes=400)))
                result=collect('Qwen/Qwen3-4B','old');rows=result['baselines']
                lookup={(r['method'],r['dataset']):r for r in rows}
                self.assertFalse(result['baselines_reexecuted'])
                self.assertTrue(lookup['baselinebf16','arcc']['accuracy_comparable'])
                self.assertIsNone(lookup['baselinebf16','siqa']['accuracy'])
                self.assertEqual(lookup['baselinebf16','siqa']['accuracy_raw'],.75)
                self.assertFalse(lookup['baseline4bit','arcc']['accuracy_comparable'])
                self.assertTrue(lookup['baseline4bit','arcc']['storage_comparable'])
                self.assertFalse(lookup['baseline8bit','arcc']['available'])
                self.assertTrue(lookup['baselinebf16','arcc']['source_sha256'])
            finally:os.chdir(original)

if __name__=='__main__':unittest.main(verbosity=2)
