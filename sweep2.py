"""Targeted sweep: oracle-mask XOR(k=2), separate clause/head init, loss path, lr."""
import itertools, json, sys, torch
from multiprocessing import Pool
from torch import nn
from nrn.modules.brn import BanditNRNModule
n=20
def run(c):
    torch.set_num_threads(1); torch.manual_seed(c["seed"]); k=c["k"]
    x=torch.randint(0,2,(400,n)).float(); y=x[:,:k].sum(1)%2
    xt=torch.randint(0,2,(3000,n)).float(); yt=xt[:,:k].sum(1)%2
    m=BanditNRNModule(n,1,[c["width"]],[str(i) for i in range(n)],c["nsel"],c["nsel"],c["nsel"],.5,1.96,'dnf',False,c["cw"],logits=c["logits"])
    mk=m.model[0].mask
    for j in range(mk.shape[1]): mk[0,j]=torch.cat([torch.arange(k),(torch.randperm(n-k)+k)[:c["nsel"]-k]])
    with torch.no_grad():
        h=m.output_layer.weights
        if c["head"]=="pos": h.uniform_(0,c["hs"])
        elif c["head"]=="signed": h.uniform_(-c["hs"],c["hs"])
        else: h.fill_(c["hs"])
    opt=(torch.optim.Adam if c["opt"]=="adam" else torch.optim.SGD)(m.parameters(),lr=c["lr"])
    bce=nn.BCEWithLogitsLoss()
    for s in range(c["steps"]):
        opt.zero_grad(); o=m(x).reshape(-1)
        l=bce(o,y) if c["logits"] else nn.functional.binary_cross_entropy(o.clamp(1e-4,1-1e-4),y)
        l.backward(); opt.step()
    with torch.no_grad():
        o=lambda a:(m(a).reshape(-1)>(0 if c["logits"] else .5)).float()
        return dict(cfg=c,tr=(o(x)==y).float().mean().item(),te=(o(xt)==yt).float().mean().item())
if __name__=="__main__":
    grid=[dict(k=2,nsel=ns,width=w,cw=cw,hs=hs,head=hd,logits=lg,lr=lr,opt=op,seed=0,steps=2500)
      for ns,w,cw,hs,hd,lg,lr,op in itertools.product([2,4],[64,256],[0.2,0.5,1.0,2.0],[0.05,0.3,1.0],["pos","signed","const"],[False,True],[3e-3,3e-2],["adam","sgd"])]
    with Pool(8) as p: R=p.map(run,grid)
    json.dump(R,open("runs/sweep2.json","w"))
    R.sort(key=lambda r:-r["te"]); print("total",len(R),"solved(te>.95):",sum(r["te"]>.95 for r in R))
    for r in R[:15]: print(round(r["tr"],2),round(r["te"],2),{k:v for k,v in r["cfg"].items() if k not in("k","seed","steps")})
