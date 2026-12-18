import unittest
from pathlib import Path
from methods.stripv12.stripv12_paths import task_dir, summary_dir


class PathTests(unittest.TestCase):
    def test_model_task_mode_run(self):
        self.assertEqual(task_dir('outputs','Qwen/Qwen3-4B','arcc','stripv12_activation','run1'),
                         Path('outputs/stripv12/Qwen3-4B/arcc/stripv12_activation/run1'))
        self.assertEqual(summary_dir('Qwen/Qwen3-8B','run1'),
                         Path('logs/summaries/stripv12/Qwen3-8B/run1'))
