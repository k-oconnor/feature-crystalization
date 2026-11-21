"""Output-only training of learned accumulator state machines."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.accumulator import Accumulator,dataset

def run(a):
    torch.set_num_threads(1);out=Path('runs/accumulator')/f'{a.kind}_w{a.width}'
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);models=[]
    for seed in range(4):torch.manual_seed(seed);models.append(Accumulator(a.kind,a.width))
    template=models[0];keys=list(template.state_dict());ps=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in models])) for k in keys]);opt=torch.optim.Adam(ps,lr=.003)
    d=dataset();torch.save(d,out/'data.pt');g=torch.Generator().manual_seed(17519);start=0
    if a.resume:
        ck=torch.load(out/'latest.pt',weights_only=True);start=ck['step']
        if a.steps<=start:raise ValueError('Requested steps must exceed the saved checkpoint step')
        for p,q in zip(ps,ck['params']):p.data.copy_(q)
        opt.load_state_dict(ck['optimizer']);g.set_state(ck['rng'])
    plan=dict(kind=a.kind,width=a.width,state=4,seeds=list(range(4)),parameters=sum(p.numel() for p in template.parameters()),lr=.003,batch_size=64,loss='MSE on4 visible register bits only',steps=a.steps,training='512 length8 programs; ADD/HOLD/RESET probabilities .6/.25/.15; modulo16',data_seed=d['train_seed'],transition_coverage=d['transition_coverage'])
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    def forward(x):return vmap(lambda z:functional_call(template,dict(zip(keys,z)),(x,)))(tuple(ps))
    @torch.no_grad()
    def evaluate(step):
        metrics={}
        for key in ['train','held','long']:
            bit=torch.zeros(4,dtype=torch.long);register=torch.zeros_like(bit);program=torch.zeros_like(bit)
            for x,y in zip(d[key]['x'].split(64),d[key]['y'].split(64)):
                wrong=(forward(x)>=.5)!=y.bool();bit+=wrong.sum((1,2,3));register+=wrong.any(3).sum((1,2));program+=wrong.any(3).any(2).sum(1)
            metrics[key]=(bit,register,program)
        rows=[dict(seed=i,**{key:dict(bit_errors=int(v[0][i]),register_errors=int(v[1][i]),program_errors=int(v[2][i]),bits=d[key]['y'].numel()) for key,v in metrics.items()}) for i in range(4)]
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,trials=rows))+'\n')
        ck=dict(step=step,params=[p.detach().clone() for p in ps]);torch.save(ck,out/f'step_{step:06d}.pt');torch.save(dict(**ck,optimizer=opt.state_dict(),rng=g.get_state()),out/'latest.pt')
        print(a.kind,a.width,step,'best train bits',int(metrics['train'][0].min()),'best long',int(metrics['long'][0].min()),flush=True)
        return rows
    if not a.resume:evaluate(0)
    for step in range(start+1,a.steps+1):
        ids=torch.randperm(512,generator=g)[:64];opt.zero_grad();loss=(forward(d['train']['x'][ids])-d['train']['y'][ids]).square().mean((1,2,3)).sum();loss.backward();opt.step()
        if step%500==0 or step==a.steps:rows=evaluate(step)
    (out/'summary.json').write_text(json.dumps(dict(plan=plan,step=a.steps,final=rows),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['logic','mlp'],required=True);p.add_argument('--width',type=int,default=128);p.add_argument('--steps',type=int,default=5000);p.add_argument('--resume',action='store_true');run(p.parse_args())
