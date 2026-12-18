"""CUDA parity checks for mixed precision SVD and baseline INT8 acceleration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from methods.stripv12.stripv12_runtime import Rows, Projection as Ref
from accel.component import linear,Projection,W8Linear
from mlp_baselines import W8Linear as RefW8

torch.manual_seed(42)
for bits in (4,8,16):
 for trans in (False,True):
  rows=Rows(torch.randn(35,71,device='cuda'),bits)
  x=torch.randn(2,7,35 if trans else 71,device='cuda',dtype=torch.bfloat16)
  w=rows.unpack().to(x.dtype)
  a=torch.nn.functional.linear(x,w.T if trans else w);b=linear(x,rows,trans)
  torch.testing.assert_close(a,b,atol=.03,rtol=.02)
  print(bits,trans,float((a-b).abs().max()))
u=torch.randn(9,71,device='cuda');s=torch.rand(9,device='cuda');v=torch.randn(9,65,device='cuda')
r=Ref(u,s,v,[4,8,16]*3);a=Projection(r);x=torch.randn(2,7,65,device='cuda',dtype=torch.bfloat16)
torch.testing.assert_close(r(x),a(x),atol=.25,rtol=.03)
r=RefW8(torch.randn(35,71,device='cuda',dtype=torch.bfloat16));a=W8Linear(r)
x=torch.randn(2,7,71,device='cuda',dtype=torch.bfloat16)
torch.testing.assert_close(r(x),a(x),atol=.03,rtol=.02)
print('All acceleration checks passed')
