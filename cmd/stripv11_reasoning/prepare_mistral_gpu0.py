"""Prepare public Mistral base v0.3, then run its independent GPU0 ratio worker."""
from huggingface_hub import snapshot_download
import subprocess,os
model='mistralai/Mistral-7B-v0.3'
print('Downloading',model,flush=True)
snapshot_download(model,cache_dir='/workspace/P78123011/cache',
                  allow_patterns=['config.json','generation_config.json','model.safetensors.index.json',
                                  'model-*.safetensors','tokenizer*','special_tokens_map.json'],
                  max_workers=3)
print('Checkpoint ready',model,flush=True)
os.execv('/dataspace/P78123011/miniconda3/envs/py31014/bin/python',
         ['python','-u','cmd/stripv11_reasoning/model_ratios_gpu0.py','--model',model])
