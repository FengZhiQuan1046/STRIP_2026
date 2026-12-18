"""Protect public mode names and resource roots after source relocation."""
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


class RepositoryLayoutTests(unittest.TestCase):
    def test_public_v14_mode_is_not_a_source_directory(self):
        from run_stripv14 import parse_args
        args=parse_args(['--mode','stripv14','--model','Qwen/Qwen3-4B','--scores-only'])
        self.assertEqual(args.mode,'stripv14')
        self.assertTrue(args.no_profile)
        self.assertTrue(args.scores_only)

    def test_output_storage_roots_remain_at_repository_level(self):
        from core import npz_storage,result_paths
        self.assertEqual(npz_storage.REPO_ROOT,ROOT)
        self.assertEqual(npz_storage.NPZ_ROOT,ROOT/'npz_artifacts')
        self.assertEqual(result_paths.ROOT,ROOT)

    def test_external_gisp_lookup_stays_in_workspace(self):
        from methods.stripv13 import stripv13_eval
        from methods.stripv14.gisp_obqa import SOURCE
        self.assertEqual(stripv13_eval.ROOT,ROOT)
        self.assertEqual(SOURCE,ROOT.parent/'GISP/modules/data/data_prune_ds.py')

if __name__=='__main__':unittest.main()
