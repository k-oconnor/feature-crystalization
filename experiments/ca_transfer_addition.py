"""Paired four-condition CA feature transfer to addition; sum labels only."""
import argparse,hashlib,json
from pathlib import Path
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.ca_transfer_adder import CATransferAdder,SOURCE
from models.serial_addition import data


def run(a):
    torch.set_num_threads(1);out=Path(a.out)/a.condition
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    models=[CATransferAdder(a.condition,i) for i in range(8)];template=models[0];keys=list(template.state_dict())
    ps=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in models])) for k in keys]);opt=torch.optim.Adam(ps,lr=.003)
    d=data();torch.save(d,out/'data.pt');start=0
    if a.resume:
        ck=torch.load(out/'latest.pt',weights_only=True);start=ck['step']
        if a.steps<=start:raise ValueError('Target must exceed saved step')
        for p,q in zip(ps,ck['params']):p.data.copy_(q)
        opt.load_state_dict(ck['optimizer'])
    plan=dict(condition=a.condition,parameters=sum(p.numel() for p in template.parameters()),seeds=list(range(8)),steps=a.steps,
        source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),source_seed=1,
        mapping='CA decoder L,C,R inputs map to a,b,h; eight rule inputs clamped1. Encoder and CA output head discarded. Both sum and next-memory heads freshly initialized, paired across arms.',
        trainable='All88 clause weights and16 head weights; positive weights on constant-one inputs may have zero gradients',
        optimizer='Adam',lr_schedule={'0':.003,'20000':.0003,'50000':.00003,'80000':.000003},loss='MSE on visible sum bits only',
        data='Original192/64 split of four-bit operand pairs; LSB-first, extra zero-input overflow step; fixed64 sixteen-bit pairs for monitoring',
        limitation='One selected learned CA source; eight seeds vary fresh heads and random/shuffled features, not independently pretrained sources')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    def forward(x):return vmap(lambda p:functional_call(template,dict(zip(keys,p)),(x,)))(tuple(ps))
    @torch.no_grad()
    def evaluate(step):
        metrics={}
        for k in ['train','held','long']:
            p=forward(d[k]);y=d[k+'_y'];bad=(p>=.5)!=y.bool()
            metrics[k]=[dict(bit_errors=int(bad[i].sum()),sequence_errors=int(bad[i].any(-1).sum()),bits=y.numel(),mse=float((p[i]-y).square().mean())) for i in range(8)]
        rows=[dict(seed=i,**{k:v[i] for k,v in metrics.items()}) for i in range(8)]
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,lr=opt.param_groups[0]['lr'],trials=rows))+'\n')
        ck=dict(step=step,params=[p.detach().clone() for p in ps],optimizer=opt.state_dict())
        torch.save(ck,out/'latest.pt');torch.save(ck,out/f'step_{step:06d}.pt')
        print(a.condition,step,'all-monitor-perfect',sum(all(r[k]['bit_errors']==0 for k in metrics) for r in rows),'/8',flush=True)
        return rows
    if start==0:evaluate(0)
    for step in range(start+1,a.steps+1):
        lr=.003 if step<=20000 else .0003 if step<=50000 else .00003 if step<=80000 else .000003
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad();loss=(forward(d['train'])-d['train_y']).square().mean((1,2)).sum()
        if not torch.isfinite(loss):raise FloatingPointError(step)
        loss.backward();opt.step()
        if step%250==0 or step==a.steps:rows=evaluate(step)
    (out/'summary.json').write_text(json.dumps(dict(plan=plan,step=a.steps,final=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--condition',required=True,choices=['random','learned','wsp','shuffled'])
    p.add_argument('--steps',type=int,default=100000);p.add_argument('--out',default='runs/ca_transfer_addition');p.add_argument('--resume',action='store_true');run(p.parse_args())
