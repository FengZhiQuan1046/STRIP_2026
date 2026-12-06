#!/usr/bin/env python3
"""Export all Wdown SVD directions for subsequent semantic judging (not scores)."""
import argparse
import gc
import json
import os
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nana_qwen import decompose


def save(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-dir', default='/workspace/P78123011/cache')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'status.json', {'state': 'loading', 'model': args.model})
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    config = model.config
    save(out / 'metadata.json', {'model': args.model, 'revision': config._commit_hash,
        'matrix': 'mlp.down_proj', 'projection': 'lm_head @ U', 'top_tokens': 20,
        'signs': ['positive', 'negative'], 'svd_dtype': 'float32',
        'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu': torch.cuda.get_device_name(),
        'layers': config.num_hidden_layers, 'directions_per_layer': config.hidden_size,
        'total_subspaces': config.num_hidden_layers * config.hidden_size,
        'semantic_judging': 'pending; exported tokens are not interpretability labels'})
    head = model.get_output_embeddings().weight.detach().float()
    # One layer at a time; never retain all factors or vocabulary projections.
    with torch.inference_mode():
        for layer_id, layer in enumerate(model.model.layers):
            path = out / f'layer_{layer_id:02d}.jsonl'
            if path.exists():
                records = [json.loads(line) for line in path.read_text().splitlines()]
                if len(records) == 2 * config.hidden_size:
                    print(f'{args.model} layer {layer_id}: already exported', flush=True)
                    continue
                raise ValueError(f'Incomplete existing layer: {path}')
            start = time.time()
            u, singular, vh = decompose(layer.mlp.down_proj.weight, 'gesvd')
            probes = torch.randn(vh.shape[1], 8, device='cuda', generator=torch.Generator(device='cuda').manual_seed(42))
            original = layer.mlp.down_proj.weight.float() @ probes
            recovered = u @ (singular[:, None] * (vh @ probes))
            error = float((recovered - original).norm() / original.norm())
            if error > 2e-4:
                raise RuntimeError(f'SVD reconstruction error: {error}')
            del vh, probes, original, recovered
            temp = path.with_suffix('.jsonl.tmp')
            with temp.open('w') as stream:
                for offset in range(0, u.shape[1], 64):
                    scores = head @ u[:, offset:offset + 64]
                    for sign, multiplier in [('positive', 1), ('negative', -1)]:
                        values, ids = torch.topk(multiplier * scores, 20, dim=0)
                        ids, values = ids.T.tolist(), values.T.tolist()
                        for j, (token_ids, token_scores) in enumerate(zip(ids, values)):
                            component = offset + j
                            record = {'layer': layer_id, 'component': component, 'polarity': sign,
                                'singular_value': float(singular[component]), 'token_ids': token_ids,
                                'tokens': [tokenizer.decode([i]) for i in token_ids], 'scores': token_scores}
                            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    del scores
            temp.replace(path)
            del u, singular
            gc.collect()
            torch.cuda.empty_cache()
            save(out / 'status.json', {'state': 'exporting', 'completed_layers': layer_id + 1,
                'total_layers': config.num_hidden_layers, 'last_svd_relative_error': error})
            print(f'{args.model} layer {layer_id}: exported, {time.time()-start:.1f}s, SVD error {error:.3g}', flush=True)
    save(out / 'status.json', {'state': 'tokens_complete_awaiting_judging',
        'completed_layers': config.num_hidden_layers, 'total_layers': config.num_hidden_layers})


if __name__ == '__main__':
    main()
