"""Shared hidden XOR motifs: pretrain compositions, probe never-supervised features.

Original synthetic adaptation, not an exact reproduction of a literature protocol.
Teacher motifs are withheld from pretraining loss and used only for analysis.
"""
import argparse,json,time
from pathlib import Path
import torch
from torch import nn
from models.restricted_nrn import RestrictedNRN

class FeatureNet(nn.Module):
    def __init__(self,kind,inputs=32,hidden=128,features=16):
        super().__init__();self.kind=kind
        if kind=='logic':
            self.encoder=RestrictedNRN(inputs,hidden,clause_scale=2/inputs,head_mass=1.,outputs=features)
            self.decoder=RestrictedNRN(features,128,clause_scale=2/features,head_mass=1.,outputs=3)
            with torch.no_grad():
                self.encoder.head_weights.abs_();self.decoder.head_weights.abs_()
        else:
            self.encoder=nn.Sequential(nn.Linear(inputs,hidden),nn.ReLU(),nn.Linear(hidden,features),nn.Sigmoid())
            self.decoder=nn.Sequential(nn.Linear(features,128),nn.ReLU(),nn.Linear(128,3),nn.Sigmoid())
    def forward(self,x):return self.decoder(self.encoder(x))

def labels(x,ix):
    z=torch.stack([(x[:,a].bool()^x[:,b].bool()).float() for a,b in ix],1)
    a,b,c=z.unbind(1)
    y=torch.stack([a*b,1-(1-b)*(1-c),(a.bool()^c.bool()).float()],1)
    return y,z

def data(seed=83629):
    g=torch.Generator().manual_seed(seed)
    ix=torch.randperm(32,generator=g)[:6].reshape(3,2)
    # Sampling unique examples makes every split strictly disjoint.
    x=torch.unique(torch.randint(0,2,(30000,32),generator=g),dim=0).float()
    x=x[torch.randperm(len(x),generator=g)][:28672]
    y,z=labels(x,ix)
    return x,y,z,ix

@torch.no_grad()
def accuracy(m,x,y):
    p=torch.cat([m(b) for b in x.split(512)])
    ok=(p>=.5)==y.bool()
    return dict(bit_accuracy=float(ok.float().mean()),all_tasks_accuracy=float(ok.all(1).float().mean()),
        per_task=ok.float().mean(0).tolist(),mse=float((p-y).square().mean()))

def run(a):
    torch.set_num_threads(2);torch.manual_seed(a.seed)
    out=Path(a.out)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    x,y,z,ix=data(a.data_seed)
    torch.save(dict(x=x,y=y,z=z,pairs=ix,splits=dict(train=[0,8192],monitor=[8192,12288],probe=[12288,16384],test=[16384,28672])),out/'data.pt')
    m=FeatureNet(a.kind)
    if a.freeze_encoder:
        for p in m.encoder.parameters():p.requires_grad_(False)
    opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=a.lr)
    g=torch.Generator().manual_seed(913)
    config=dict(kind=a.kind,seed=a.seed,data_seed=a.data_seed,freeze_encoder=a.freeze_encoder,lr=a.lr,steps=a.steps,parameters=sum(p.numel() for p in m.parameters()),
        task='32 uniform binary inputs, 3 hidden XOR pairs; supervise AND(z0,z1), OR(z1,z2), XOR(z0,z2)',
        targets_hidden_from_training=True,init='fan-scaled signed clauses, positive heads' if a.kind=='logic' else 'PyTorch default')
    (out/'config.json').write_text(json.dumps(config,indent=2));start=time.time()
    def record(step):
        r=dict(step=step,train=accuracy(m,x[:8192],y[:8192]),monitor=accuracy(m,x[8192:12288],y[8192:12288]),seconds=time.time()-start)
        torch.save(dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),rng=g.get_state()),out/f'step_{step:06d}.pt')
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        print(a.kind,step,r['train']['per_task'],r['monitor']['per_task'],flush=True)
        return r
    record(0)
    for step in range(1,a.steps+1):
        ids=torch.randint(0,8192,(256,),generator=g)
        opt.zero_grad();loss=(m(x[ids])-y[ids]).square().mean();loss.backward();opt.step()
        if step%500==0 or step==a.steps:final=record(step)
    (out/'result.json').write_text(json.dumps(dict(config=config,final=final),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['logic','mlp'],required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--steps',type=int,default=10000);p.add_argument('--out',required=True)
    p.add_argument('--data-seed',type=int,default=83629);p.add_argument('--freeze-encoder',action='store_true')
    run(p.parse_args())
