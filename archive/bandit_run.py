"""Real NRN (BanditNRNClassifier) with step-level loop + real bandit prune-and-grow on k-sparse parity."""
import json, sys, torch
from torch import nn
from nrn.models import BanditNRNClassifier

def labels(allx,task,k):
    if task=="parity": return (allx[:,:k].sum(1)%2)
    a=lambda i:allx[:,i]
    return torch.clamp(a(0)*a(1)*a(2)+a(3)*(1-a(4))*a(5),max=1)  # (x0&x1&x2)|(x3&~x4&x5)

def make_data(n,k,ntrain,task="parity"):
    g=torch.Generator().manual_seed(1234)
    allx=torch.tensor([[(i>>b)&1 for b in range(n)] for i in range(2**n)],dtype=torch.float32)
    perm=torch.randperm(2**n,generator=g); y=labels(allx,task,k)
    tr,te=perm[:ntrain],perm[ntrain:]; return allx[tr],y[tr],allx[te],y[te]

def run(c, snap=None):
    torch.manual_seed(c["seed"]); n,k=c["n"],c["k"]
    x,y,xt,yt=make_data(n,k,c["ntrain"],c.get("task","parity"))
    model=BanditNRNClassifier(target_names=["y"],feature_names=[f"x{i}" for i in range(n)],input_size=n,output_size=1,
        layer_sizes=c["layers"],n_selected_features_input=c["nsel"],n_selected_features_internal=c["nsel"],n_selected_features_output=c["nsel"],
        perform_prune_quantile=c["q"],ucb_scale=1.96,normal_form='dnf',delta=c["delta"],prune_strategy='class',bootstrap=False,swa=False,
        add_negations=c["neg"],weight_init=c["cw"],policy_init=torch.ones(1,n),logits=False)
    rn=model.rn
    with torch.no_grad():
        h=rn.output_layer.weights
        if c["head"]=="pos": h.uniform_(0,c["hs"])
        elif c["head"]=="signed": h.uniform_(-c["hs"],c["hs"])
        else: h.fill_(c["hs"])
    mk=lambda: torch.optim.AdamW(rn.parameters(),lr=c["lr"],weight_decay=c["wd"])
    opt=mk()
    acc=lambda a,b:((rn(a).reshape(-1)>.5).float()==b).float().mean().item()
    curve=[]
    for s in range(c["steps"]+1):
        opt.zero_grad(); l=nn.functional.binary_cross_entropy(rn(x).reshape(-1).clamp(1e-4,1-1e-4),y); l.backward(); opt.step()
        if c["prune_every"] and s>0 and s%c["prune_every"]==0 and s<=c["prune_until"]:
            model.update_policy(None,None,None); model.perform_prune(None); opt=mk()
        if s%250==0:
            with torch.no_grad(): curve.append((s,round(acc(x,y),3),round(acc(xt,yt),3)))
            if snap: snap(s,rn)
    return dict(cfg=c,curve=curve,final_tr=curve[-1][1],final_te=curve[-1][2],max_te=max(q[2] for q in curve))

BASE=dict(n=12,k=3,ntrain=300,seed=0,layers=[64],nsel=4,q=0.7,delta=2.0,neg=False,cw=1.0,head="signed",hs=0.3,lr=3e-2,wd=0.0,steps=4000,prune_every=100,prune_until=3000)
if __name__=="__main__":
    c=dict(BASE); c.update(json.loads(sys.argv[1]) if len(sys.argv)>1 else {})
    r=run(c); print(r["curve"][::2]); print("final",r["final_tr"],r["final_te"],"max_te",r["max_te"])
