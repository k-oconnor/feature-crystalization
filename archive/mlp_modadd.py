import sys, torch, time
from torch import nn
from archive.modadd import data
torch.set_num_threads(8)
print("cuda",torch.cuda.is_available())
Xtr,ytr,Xte,yte=data(97,0.5)
for wd in [0.0,1.0]:
    torch.manual_seed(0); H=256
    m=nn.Sequential(nn.Linear(194,H),nn.ReLU(),nn.Linear(H,97)); print("params",sum(p.numel() for p in m.parameters()))
    o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=wd); t=time.time()
    for s in range(6001):
        o.zero_grad(); l=nn.functional.cross_entropy(m(Xtr),ytr); l.backward(); o.step()
        if s%500==0:
            with torch.no_grad(): a=lambda X,y:(m(X).argmax(1)==y).float().mean().item(); print("wd",wd,s,round(l.item(),3),"tr",round(a(Xtr,ytr),3),"te",round(a(Xte,yte),3),flush=True)
    print("secs",round(time.time()-t))
