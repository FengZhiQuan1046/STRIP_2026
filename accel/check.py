"""Run as python -m accel.check --device 0. Small, nonexclusive GPU checks."""
import argparse,json
import torch
import triton
from torch import nn
from methods.stripv11.stripv11_layers import PackedW4Linear, SplitPrecisionMLP
from accel.w4a16 import Linear
from accel.split_mlp import SplitMLP


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',type=int,default=0)
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--qwen4b-shapes',action='store_true');args=p.parse_args()
    torch.cuda.set_device(args.device);torch.manual_seed(42)
    results=[]
    shapes=[(1,33,65,64),(17,96,128,64),(4,40,70,32)]
    if args.qwen4b_shapes:
        shapes += [(1,4864,2560,64),(16,2560,4864,64)]
    for m,n,k,g in shapes:
        w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.05
        ref=PackedW4Linear(w,g)
        fast=Linear(ref)
        x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
        a,b=ref(x),fast(x)
        torch.testing.assert_close(a,b,rtol=.02,atol=.02)
        results.append(dict(shape=[m,n,k],max_abs_error=float((a-b).abs().max())))
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj=nn.Linear(128,256,bias=False)
            self.up_proj=nn.Linear(128,256,bias=False)
            self.down_proj=nn.Linear(256,128,bias=False)
            self.act_fn=nn.SiLU()
    ref=SplitPrecisionMLP(MLP().cuda().bfloat16(),list(range(0,256,2)))
    fast=SplitMLP(ref)
    x=torch.randn(2,7,128,device='cuda',dtype=torch.bfloat16)
    a,b=ref(x),fast(x)
    torch.testing.assert_close(a,b,rtol=.03,atol=.01)
    results.append(dict(split_mlp_max_abs_error=float((a-b).abs().max())))
    if args.benchmark:
        # Shared GPU measurements are exploratory, not a controlled speedup claim.
        results.append(dict(reference_ms=triton.testing.do_bench(lambda:ref(x)),
                            accel_ms=triton.testing.do_bench(lambda:fast(x)),
                            conditions='small synthetic MLP; GPU exclusivity not guaranteed'))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
