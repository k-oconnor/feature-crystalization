import torch, itertools
from torch import nn
from nrn.modules.brn import BanditNRNModule
n=20
def go(k,nsel,winit,layers,lr,seed=0,ntr=400,steps=3000):
    torch.manual_seed(seed)
    x=torch.randint(0,2,(ntr,n)).float(); y=x[:,:k].sum(1)%2
    xt=torch.randint(0,2,(3000,n)).float(); yt=xt[:,:k].sum(1)%2
    m=BanditNRNModule(n,1,layers,[str(i) for i in range(n)],nsel,nsel,nsel,.5,1.96,'dnf',False,winit,logits=False)
    opt=torch.optim.Adam(m.parameters(),lr=lr)
    for s in range(steps):
        opt.zero_grad(); p=m(x).reshape(-1).clamp(1e-4,1-1e-4); l=nn.functional.binary_cross_entropy(p,y); l.backward(); opt.step()
    a=lambda x,y:((m(x).reshape(-1)>.5).float()==y).float().mean().item()
    return round(a(x,y),2),round(a(xt,yt),2)
for k in [2,3]:
  for nsel,winit,layers in itertools.product([k,6,20],[0.2,0.5,1.0],[[64],[256,64]]):
    print("k",k,"nsel",nsel,"winit",winit,layers,"tr/te",go(k,nsel,winit,layers,1e-2),flush=True)
