"""Group-dot correctness against FP32 dequantization, padded tails, and fused add."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from methods.stripv11.stripv11_layers import PackedW4Linear
from accel.group_dot import linear

torch.manual_seed(42)
for m,n,k in [(1,33,65),(17,96,128),(4,40,70),(32,129,192)]:
    source=PackedW4Linear(torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.05)
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
    out=linear(x,source.packed,source.scales,k)
    ref=torch.nn.functional.linear(x.float(),source.weight()).bfloat16()
    torch.testing.assert_close(out,ref,atol=.01,rtol=.02)
    residual=torch.randn_like(out)
    fused=linear(x,source.packed,source.scales,k,residual=residual)
    torch.testing.assert_close(fused,out+residual,atol=.01,rtol=.02)
    print((m,n,k),'PASS',float((out-ref).abs().max()))
from torch import nn
from methods.stripv11.stripv11_layers import SplitPrecisionMLP
from accel.group_dot import SplitMLP
class MLP(nn.Module):
 def __init__(self):
  super().__init__();self.gate_proj=nn.Linear(128,256,bias=False);self.up_proj=nn.Linear(128,256,bias=False)
  self.down_proj=nn.Linear(256,128,bias=False);self.act_fn=nn.SiLU()
source=SplitPrecisionMLP(MLP().cuda().bfloat16(),list(range(0,256,2)))
a,b=SplitMLP(source,fused_add=False),SplitMLP(source,fused_add=True)
x=torch.randn(2,7,128,device='cuda',dtype=torch.bfloat16)
torch.testing.assert_close(a(x),b(x),atol=.01,rtol=.02)
print('Full split MLP fused-add equivalence PASS')
