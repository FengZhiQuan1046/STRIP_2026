"""Signed Frobenius projections of a trained LoRA update onto native weight DEUs."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / 'core/npz_storage.py').is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from core.npz_storage import npz_path, npz_glob

import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np
import torch
from safetensors import safe_open
from huggingface_hub import snapshot_download
from tqdm import tqdm


def project(weight, a, b, scale):
    u, sigma, vh = torch.linalg.svd(weight.float(), full_matrices=False, driver='gesvd' if weight.is_cuda else None)
    # <u_i v_i^T, scale B A>, without constructing a full delta matrix.
    left, right = u.T @ b.float(), a.float() @ vh.T
    coefficient = scale * (left * right.T).sum(1)
    norm2 = scale**2 * ((b.float().T @ b.float()) * (a.float() @ a.float().T)).sum()
    captured = coefficient.square().sum()
    return sigma, coefficient, norm2, captured


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter_dir',required=True,type=Path)
    parser.add_argument('--output_dir',required=True,type=Path)
    args=parser.parse_args()
    cfg=json.loads((args.adapter_dir/'run_config.json').read_text())
    state=torch.load(args.adapter_dir/'adapter.pt',map_location='cpu',weights_only=True)
    project_state(cfg, state, args.output_dir, str(args.adapter_dir))


def project_state(cfg, state, output_dir, adapter_source='in-memory LoRA'):
    source=Path(cfg['model_name_or_path'])
    if not source.is_dir():
        source=Path(snapshot_download(cfg['model_name_or_path'],cache_dir=cfg['cache_dir'],local_files_only=True))
    index=source/'model.safetensors.index.json'
    mapping=json.loads(index.read_text())['weight_map'] if index.exists() else None
    output_dir.mkdir(parents=True,exist_ok=True)
    scale=cfg['lora_alpha']/cfg['lora_rank']
    coefficients={};summaries=[];heat={}
    keys=sorted(k for k in state if '.lora_A.' in k and k.endswith('.weight'))
    if not keys: raise ValueError('No LoRA A weights found')
    for key in tqdm(keys,desc='Projecting LoRA onto native DEUs',unit='matrix'):
        module=key.split('.lora_A.')[0]
        bkey=key.replace('.lora_A.','.lora_B.')
        weight_key=module+'.weight'
        filename=mapping[weight_key] if mapping else 'model.safetensors'
        with safe_open(source/filename,framework='pt',device='cpu') as f:
            weight=f.get_tensor(weight_key).to('cuda')
        sigma,c,norm2,captured=project(weight,state[key].to('cuda'),state[bkey].to('cuda'),scale)
        signed=c.cpu().numpy(); singular=sigma.cpu().numpy()
        coefficients[module+'.coefficient']=signed
        coefficients[module+'.sigma']=singular
        fraction=(captured/norm2).item() if norm2>0 else 0.
        summaries.append(dict(module=module,deus=len(signed),positive=int((signed>0).sum()),negative=int((signed<0).sum()),
            delta_norm=float(norm2.sqrt()),deu_energy_fraction=fraction,off_deu_energy_fraction=max(0.,1-fraction)))
        layer=int(re.search(r'layers\.(\d+)',module).group(1));kind=module.rsplit('.',1)[-1]
        heat.setdefault(kind,{})[layer]=signed
        np.savez_compressed(npz_path(output_dir/'deu_coefficients.npz'),**coefficients)
        del weight,sigma,c,norm2,captured
    with (output_dir/'module_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    kinds=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj']
    fig,axes=plt.subplots(3,2,figsize=(19,13),constrained_layout=True)
    bound=max(float(np.abs(v).max()) for group in heat.values() for v in group.values()) or 1.
    for ax,kind in zip(axes.flat,kinds):
        group=heat[kind];layers=sorted(group);matrix=np.stack([group[i] for i in layers])
        im=ax.imshow(matrix,aspect='auto',origin='lower',cmap='RdBu_r',vmin=-bound,vmax=bound,
            extent=(-.5,matrix.shape[1]-.5,layers[0]-.5,layers[-1]+.5),interpolation='nearest')
        ax.set_title(kind);ax.set_xlabel('Native DEU index (descending pretrained singular value)');ax.set_ylabel('Layer')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Signed coefficient u_i^T ΔW v_i (LoRA scaling included)',shrink=.85)
    fig.suptitle(f"{cfg['task_name'].upper()} | {source.parent.parent.name} | final LoRA rank {cfg['lora_rank']}")
    fig.savefig(output_dir/'signed_deu_projection.png',dpi=220)
    fig.savefig(output_dir/'signed_deu_projection.pdf')
    plt.close(fig)
    (output_dir/'analysis_config.json').write_text(json.dumps(dict(model=str(source),adapter=adapter_source,
        scaling=scale,definition='c_i = u_i^T (alpha/r B A) v_i; unit Frobenius DEUs',svd_dtype='float32',
        note='Only native paired singular directions are projected; off-diagonal and rectangular complement updates remain.'),indent=2))


if __name__=='__main__':main()
