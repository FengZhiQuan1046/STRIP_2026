"""Repository STRIP paths must be version/model/dataset, including old callers."""
import subprocess
import unittest
from types import SimpleNamespace

from core.result_paths import ROOT, normalize


class ResultPathTest(unittest.TestCase):
    def args(self,mode='stripv11',model='Qwen/Qwen3-4B',task='arcc',log=None,out=None):
        output=out or str(ROOT/'outputs'/mode/'backbone'/task/'r32/seed_25252/run')
        return SimpleNamespace(mode=mode,model_name_or_path=model,task_name=task,dataset_name=None,
            log_dir=log or str(ROOT/'logs'/mode/task/'run'),output_dir=output,statistics_dir=output,version='run')

    def test_all_strip_versions_and_model_names(self):
        for mode in ('stripv3','stripv4','stripv5','stripv6','stripv6_prompt','stripv6_layer','stripv7','stripv8','stripv9','stripv10','stripv11'):
            for name in ('Qwen3-4B','Qwen3-8B','Qwen3-14B'):
                args=normalize(self.args(mode=mode,model='Qwen/'+name))
                self.assertEqual(args.log_dir,str(ROOT/'logs'/mode/name/'arcc'/mode/'run'))
                self.assertEqual(args.output_dir,str(ROOT/'outputs'/mode/name/'arcc'/mode/'run'))
                self.assertEqual(args.statistics_dir,args.output_dir)
                before=vars(args).copy();normalize(args);self.assertEqual(vars(args),before)

    def test_generation_has_dataset_directly_under_model(self):
        args=self.args(task='gsm8k',log=str(ROOT/'logs/stripv11/generation/gsm8k/run'),
            out=str(ROOT/'outputs/stripv11/generation/gsm8k/r32/seed/run'))
        args.task_name=None;args.dataset_name='gsm8k'
        normalize(args)
        self.assertEqual(args.log_dir,str(ROOT/'logs/stripv11/Qwen3-4B/gsm8k/stripv11/run'))
        self.assertEqual(args.output_dir,str(ROOT/'outputs/stripv11/Qwen3-4B/gsm8k/stripv11/run'))

    def test_external_test_paths_preserved(self):
        args=self.args(log='/tmp/test-log',out='/tmp/test-output')
        before=vars(args).copy();normalize(args);self.assertEqual(vars(args),before)

    def test_existing_org_slug_and_local_checkpoint(self):
        args=self.args(log=str(ROOT/'logs/stripv11/Qwen--Qwen3-4B/arcc/run'),
            out=str(ROOT/'outputs/stripv11/Qwen--Qwen3-4B/backbone/arcc/r32/seed/run'))
        normalize(args)
        self.assertEqual(args.log_dir,str(ROOT/'logs/stripv11/Qwen3-4B/arcc/stripv11/run'))
        local=normalize(self.args(model='/models/Qwen3-14B/'))
        self.assertEqual(local.log_dir,str(ROOT/'logs/stripv11/Qwen3-14B/arcc/stripv11/run'))

    def test_shell_launcher_matches_native_rule(self):
        for mode in ('stripv6','stripv6_prompt','stripv6_layer','stripv10','stripv11'):
            script=f'''pruning_mode={mode}
MODEL_NAME_OR_PATH=Qwen/Qwen3-4B
source cmd/common/result_paths.sh
printf '%s' "$result_subdir"
'''
            result=subprocess.check_output(['bash','-c',script],cwd=ROOT,text=True)
            self.assertEqual(result,mode+'/Qwen3-4B')
        script='''pruning_mode=stripv11
MODEL_NAME_OR_PATH=Qwen/Qwen3-4B
set -- --model_name_or_path Qwen/Qwen3-8B
source cmd/common/result_paths.sh
printf '%s' "$result_subdir"
'''
        self.assertEqual(subprocess.check_output(['bash','-c',script],cwd=ROOT,text=True),'stripv11/Qwen3-8B')


if __name__=='__main__':unittest.main(verbosity=2)
