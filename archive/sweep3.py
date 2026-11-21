"""Stage search on real NRN: k-sparse parity, RANDOM masks. usage: sweep3.py stage1 N | stage2 TOPK NSEEDS"""
import json, random, sys, time, torch
from multiprocessing import Pool
from torch import nn
from nrn.modules.brn import BanditNRNModule

def run(c):
    torch.set_num_threads(1); torch.manual_seed(c["seed"]); n,k=c["n"],c["k"]
    g=torch.Generator().manual_seed(1234)            # fixed task/data split; seed varies init+masks only
    allx=torch.tensor([[(i>>b)&1 for b in range(n)] for i in range(2**n)],dtype=torch.float32) if n<=12 else None
    perm=torch.randperm(2**n,generator=g); y_all=(allx[:,:k].sum(1)%2)
    tr,te=perm[:c["ntrain"]],perm[c["ntrain"]:]
    x,y,xt,yt=allx[tr],y_all[tr],allx[te],y_all[te]
    L=c["layers"]; m=BanditNRNModule(n,1,L,[str(i) for i in range(n)],c["nsel"],c["nsel"],c["nsel"],.5,1.96,'dnf',c["neg"],c["cw"],logits=False)
    with torch.no_grad():
        h=m.output_layer.weights
        if c["head"]=="pos": h.uniform_(0,c["hs"])
        elif c["head"]=="signed": h.uniform_(-c["hs"],c["hs"])
        else: h.fill_(c["hs"])
    O={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW}[c["opt"]]
    opt=O(m.parameters(),lr=c["lr"],**({"weight_decay":c["wd"]} if c["opt"]=="adamw" else {}))
    acc=lambda a,b:((m(a).reshape(-1)>.5).float()==b).float().mean().item()
    curve=[]
    for s in range(c["steps"]+1):
        opt.zero_grad(); l=nn.functional.binary_cross_entropy(m(x).reshape(-1).clamp(1e-4,1-1e-4),y); l.backward(); opt.step()
        if s%250==0:
            with torch.no_grad(): curve.append((s,round(acc(x,y),3),round(acc(xt,yt),3)))
    return dict(cfg=c,curve=curve,final_tr=curve[-1][1],final_te=curve[-1][2],max_te=max(q[2] for q in curve))

def sample(i):
    r=random.Random(i)
    return dict(n=12,k=3,ntrain=r.choice([150,300]),seed=0,
      layers=r.choice([[16],[32],[64],[128],[32,16,8],[64,32,16]]),
      nsel=r.choice([3,4,6,8]),neg=r.choice([False,True]),cw=r.choice([0.2,0.5,1.0,2.0]),
      head=r.choice(["pos","signed","const"]),hs=r.choice([0.05,0.3,1.0]),
      opt=r.choice(["adam","adamw"]),lr=r.choice([1e-2,3e-2,1e-1]),wd=r.choice([0.0,0.01,0.1]),steps=4000)

if __name__=="__main__":
    if sys.argv[1]=="stage1":
        cfgs=[sample(i) for i in range(int(sys.argv[2]))]; out="runs/s3_stage1.jsonl"
    else:
        R=[json.loads(l) for l in open("runs/s3_stage1.jsonl")]; R.sort(key=lambda r:-r["max_te"])
        cfgs=[dict(r["cfg"],seed=s) for r in R[:int(sys.argv[2])] for s in range(1,int(sys.argv[3])+1)]; out="runs/s3_stage2.jsonl"
    with Pool(8) as p, open(out,"a") as f:
        for r in p.imap_unordered(run,cfgs): f.write(json.dumps(r)+"\n"); f.flush()
