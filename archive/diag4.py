import torch, itertools
from torch import nn
from nrn.modules.brn import BanditNRNModule
n=20
def go(k,nsel,winit,layers,lr,seed=0,ntr=400,steps=3000,oracle=True):
    torch.manual_seed(seed)
    x=torch.randint(0,2,(ntr,n)).float(); y=x[:,:k].sum(1)%2
    xt=torch.randint(0,2,(3000,n)).float(); yt=xt[:,:k].sum(1)%2
    m=BanditNRNModule(n,1,layers,[str(i) for i in range(n)],nsel,nsel,nsel,.5,1.96,'dnf',False,winit,logits=False)
    if oracle:
        mk=m.model[0].mask  # [1, out, nsel]
        for j in range(mk.shape[1]):
            rest=(torch.randperm(n-k)+k)[:nsel-k]
            mk[0,j]=torch.cat([torch.arange(k),rest])
    opt=torch.optim.Adam(m.parameters(),lr=lr)
    for s in range(steps):
        opt.zero_grad(); p=m(x).reshape(-1).clamp(1e-4,1-1e-4); l=nn.functional.binary_cross_entropy(p,y); l.backward(); opt.step()
    a=lambda x,y:((m(x).reshape(-1)>.5).float()==y).float().mean().item()
    return round(a(x,y),2),round(a(xt,yt),2)
for k in [2,3]:
  for nsel,winit,layers,lr in itertools.product([k,k+3,k+7],[0.2,1.0],[[64],[256]],[1e-2,3e-3]):
    print("k",k,"nsel",nsel,"winit",winit,layers,"lr",lr,"tr/te",go(k,nsel,winit,layers,lr),flush=True)
