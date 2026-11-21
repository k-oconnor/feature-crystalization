"""Traditional-NN reference on the identical task/split as sweep3 (n=12, k=3 parity)."""
import json, sys, torch
from torch import nn
def run(ntrain, width, wd, lr, seed, steps=4000, n=12, k=3):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(1234)
    allx=torch.tensor([[(i>>b)&1 for b in range(n)] for i in range(2**n)],dtype=torch.float32)
    perm=torch.randperm(2**n,generator=g); y=(allx[:,:k].sum(1)%2)
    tr,te=perm[:ntrain],perm[ntrain:]
    m=nn.Sequential(nn.Linear(n,width),nn.ReLU(),nn.Linear(width,1))
    o=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=wd); curve=[]
    for s in range(steps+1):
        o.zero_grad(); l=nn.functional.binary_cross_entropy_with_logits(m(allx[tr]).reshape(-1),y[tr]); l.backward(); o.step()
        if s%250==0:
            with torch.no_grad(): a=lambda i:((m(allx[i]).reshape(-1)>0).float()==y[i]).float().mean().item(); curve.append((s,round(a(tr),3),round(a(te),3)))
    return curve
if __name__=="__main__":
    for nt in [150,300]:
        for wd in [0,0.1,1.0]:
            c=run(nt,256,wd,3e-3,0); print("ntrain",nt,"wd",wd,"final tr/te",c[-1][1:],"max te",max(q[2] for q in c))
