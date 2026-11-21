import torch
from torch import nn
from nrn.modules.brn import BanditNRNModule
torch.manual_seed(0)
n=20
x=torch.randint(0,2,(400,n)).float(); y=x[:,0]
for nsel in [3,20]:
  for winit in [0.05,0.2,1.0]:
    m=BanditNRNModule(n,1,[64],[str(i) for i in range(n)],nsel,nsel,nsel,.5,1.96,'dnf',False,winit,logits=False)
    with torch.no_grad(): o0=m(x).reshape(-1); print("nsel",nsel,"winit",winit,"init out mean/std/min/max",o0.mean().item(),o0.std().item(),o0.min().item(),o0.max().item())
    opt=torch.optim.Adam(m.parameters(),lr=1e-2)
    for s in range(1500):
        opt.zero_grad(); p=m(x).reshape(-1).clamp(1e-4,1-1e-4); l=nn.functional.binary_cross_entropy(p,y); l.backward(); opt.step()
    print("   after: loss",round(l.item(),3),"acc",((m(x).reshape(-1)>.5).float()==y).float().mean().item())
