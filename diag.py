import torch
from torch import nn
from nrn.modules.brn import BanditNRNModule
torch.manual_seed(0)
def fit(name, f, k_layers=[64], nsel=3, steps=1500, lr=1e-2, winit=0.5, n=20):
    x=torch.randint(0,2,(400,n)).float(); y=f(x)
    m=BanditNRNModule(n,1,k_layers,[str(i) for i in range(n)],nsel,nsel,nsel,.5,1.96,'dnf',False,winit,logits=True)
    o=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0); b=nn.BCEWithLogitsLoss()
    for s in range(steps):
        o.zero_grad(); out=m(x).reshape(-1); l=b(out,y); l.backward(); o.step()
    print(name, "loss",round(l.item(),3),"acc",((m(x).reshape(-1)>0).float()==y).float().mean().item(), "grad-finite", all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
fit("copy x0", lambda x:x[:,0])
fit("AND x0 x1", lambda x:x[:,0]*x[:,1])
fit("OR x0 x1", lambda x:torch.clamp(x[:,0]+x[:,1],max=1))
fit("XOR x0 x1", lambda x:(x[:,0]+x[:,1])%2)
fit("XOR nsel=20", lambda x:(x[:,0]+x[:,1])%2, nsel=20)
fit("random labels", lambda x:torch.randint(0,2,(400,)).float(), [512], 8)
