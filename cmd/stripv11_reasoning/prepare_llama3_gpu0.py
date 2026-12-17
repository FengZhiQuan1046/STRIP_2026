"""Use official LLaMA3 weights after local Hugging Face access becomes available."""
import time,os
from huggingface_hub import hf_hub_download,snapshot_download
from huggingface_hub.errors import GatedRepoError
model='meta-llama/Meta-Llama-3-8B'
cache='/workspace/P78123011/cache'
while True:
    try:
        hf_hub_download(model,'config.json',cache_dir=cache)
        break
    except GatedRepoError:
        print('WAIT: official Meta-Llama-3-8B returned 401/403. Authenticate with an authorized Hugging Face account on this machine. Retrying in 300 seconds.',flush=True)
        time.sleep(300)
print('Official access confirmed. Preparing weights in',cache,flush=True)
snapshot_download(model,cache_dir=cache,allow_patterns=[
    'config.json','generation_config.json','model.safetensors.index.json',
    'model-*.safetensors','tokenizer*','special_tokens_map.json'],max_workers=3)
os.execv('/dataspace/P78123011/miniconda3/envs/py31014/bin/python',
 ['python','-u','cmd/stripv11_reasoning/model_ratios_gpu0.py','--model',model])
