"""Offline GPU smoke test of both native runners; synthetic data, not benchmark scores."""
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

root = Path(__file__).resolve().parents[1]
os.chdir(root)
cache = root / 'cache/stripv6_prompt_smoke'
cache.mkdir(parents=True, exist_ok=True)
output = root / 'outputs/stripv6_prompt/verification'
output.mkdir(parents=True, exist_ok=True)
config = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=3,
    num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=64,
    pad_token_id=0, bos_token_id=1, eos_token_id=2, num_labels=2)
config._attn_implementation = 'eager'
torch.manual_seed(19)
Qwen3ForCausalLM(config).save_pretrained(cache)
vocab = {'[PAD]': 0, '[BOS]': 1, '[EOS]': 2, '[UNK]': 3}
vocab.update({f't{i}': i+4 for i in range(60)})
tok = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
tok.pre_tokenizer = Whitespace()
PreTrainedTokenizerFast(tokenizer_object=tok, pad_token='[PAD]', bos_token='[BOS]',
    eos_token='[EOS]', unk_token='[UNK]').save_pretrained(cache)
for split, size, offset in [('train', 20, 0), ('eval', 4, 24)]:
    rows = [dict(prompt=f't{i+offset} t1 t2\nA: t3\nB: t4\nAnswer:', response='A' if i % 2 == 0 else 'B') for i in range(size)]
    (cache / f'reasoning-{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rows = [dict(prompt=f't{i+offset} t1 t2', response='#### 2') for i in range(size)]
    (cache / f'generation-{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
for suite in ('reasoning', 'generation'):
    folder = output / suite
    log = root / 'logs/stripv6_prompt/verification' / suite
    folder.mkdir(parents=True, exist_ok=True)
    log.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, f'run_{suite}.py', '--mode', 'stripv6_prompt',
        '--model_name_or_path', str(cache), '--task_name', 'arcc' if suite == 'reasoning' else 'gsm8k',
        '--train_file', str(cache/f'{suite}-train.jsonl'), '--validation_file', str(cache/f'{suite}-eval.jsonl'),
        '--max_train_steps', '1', '--num_warmup_steps', '0', '--eval_steps', '1',
        '--learning_rate', '.01', '--per_device_train_batch_size', '2', '--per_device_eval_batch_size', '2',
        '--gradient_accumulation_steps', '1', '--prompt_num_virtual_tokens', '3',
        '--stripv6_guide_samples', '2', '--stripv6_search_samples', '2', '--stripv6_verify_samples', '2',
        '--seed', '19', '--torch_dtype', 'bfloat16', '--output_dir', str(folder), '--log_dir', str(log),
        '--version', 'synthetic_smoke_only', '--skip_plot']
    if suite == 'reasoning':
        command += ['--reasoning_input_format', 'prompt_response', '--max_length', '32']
    else:
        command += ['--max_source_length', '32', '--max_target_length', '8', '--max_new_tokens', '3']
    print(f'Running {suite}: {command}', flush=True)
    subprocess.run(command, check=True)
    points = json.loads((folder/'curve_points.json').read_text())
    assert [p['pruned_matrices'] for p in points] == [0, 16, 18]
    assert all(p['samples'] == 4 and p['adaptation'] == 'soft_prompt' for p in points)
    assert not list(folder.glob('*.pt')), 'Checkpoint saving is forbidden'
    assert (folder/'run_config.json').exists()
    for figure in ('cumulative_pruning_accuracy.png', 'pruning_projection_mix.png'):
        assert (log/figure).exists()
    print(f'{suite} PASS: full 4-row synthetic split, 2 pruning rounds, both figures, no LoRA.', flush=True)
(output/'status.json').write_text(json.dumps(dict(status='complete', type='synthetic_integration_test',
    device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    suites=['reasoning','generation'], benchmark_results=False), indent=2)+'\n')
