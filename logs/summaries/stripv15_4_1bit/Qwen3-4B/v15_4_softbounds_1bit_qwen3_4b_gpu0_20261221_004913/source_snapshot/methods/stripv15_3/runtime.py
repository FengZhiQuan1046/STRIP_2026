"""Use the V15.2 byte allocation and KL exchange policy with V15.3 scores."""
from methods.stripv15_2.runtime import (Settings,compress as compress_v152,
    restore_checkpoint,nonpersistent_buffers,choice_kl,global_prefix)

def algorithm(bits):return f'mlp_global_deu_task_layermean_int{bits}_kl_exchange_v1'
ALGORITHM=algorithm(1)

def compress(*args,**kwargs):
    result=compress_v152(*args,**kwargs)
    result['algorithm']=algorithm(result['settings']['bits'])
    result['score_normalization']='per_layer_family_mean_then_global_family_sum'
    return result
