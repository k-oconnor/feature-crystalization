import json, sys, time, warnings, torch
from torch import nn
import nrn_fast; nrn_fast.patch()
from nrn.modules.brn import BanditNRNModule
from archive.modadd import data
warnings.filterwarnings("ignore")
def run(c):
    torch.set_num_threads(2); torch.manual_seed(c["seed"]); p=97
    Xtr,ytr,Xte,yte=data(p,c["frac"],0)
    m=BanditNRNModule(2*p,p,c["layers"],[str(i) for i in range(2*p)],c["nsel"],c["nsel"],c["nso"],.5,1.96,'dnf',False,c["cw"],logits=c["logits"])
    with torch.no_grad():
        h=m.output_layer.weights
        if c["head"]=="pos": h.uniform_(0,c["hs"])
        elif c["head"]=="signed": h.uniform_(-c["hs"],c["hs"])
        else: h.fill_(c["hs"])
    params=sum(q.numel() for q in m.parameters() if q.requires_grad)
    opt=torch.optim.AdamW(m.parameters(),lr=c["lr"],weight_decay=c["wd"]); curve=[]; t=time.time()
    scale=c.get("T",1.0)
    for s in range(c["steps"]+1):
        idx=torch.randperm(len(Xtr))[:c["bs"]]
        opt.zero_grad(); out=m(Xtr[idx]); l=nn.functional.cross_entropy(out*scale,ytr[idx]); l.backward(); opt.step()
        if s%c["ev"]==0:
            with torch.no_grad():
                a=lambda X,y:(m(X).argmax(1)==y).float().mean().item()
                curve.append((s,round(l.item(),3),round(a(Xtr,ytr),3),round(a(Xte,yte),3)))
            print(c["name"],curve[-1],round(time.time()-t),"s",flush=True)
    return dict(cfg=c,params=params,curve=curve)
BASE=dict(name="x",seed=0,frac=0.5,layers=[48,16],nsel=16,nso=8,cw=0.2,head="signed",hs=0.3,logits=True,lr=1e-2,wd=0.0,bs=512,steps=2000,ev=200,T=1.0)
if __name__=="__main__":
    from multiprocessing import Pool
    over=json.loads(sys.argv[1]); cfgs=[dict(BASE,**o) for o in over]
    with Pool(len(cfgs)) as pl: R=pl.map(run,cfgs)
    json.dump(R,open(sys.argv[2],"w"))
