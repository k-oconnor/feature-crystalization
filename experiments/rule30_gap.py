"""Subsampled-sequence screening for a sustained train/generalization gap.

Long and length-eight held-out sets are monitoring sets, not untouched tests.
Full-batch Adam; vectorized independent models; no regularization in stage one.
"""
import argparse
import json
import time
from pathlib import Path
import torch
from torch import nn
from torch.func import functional_call,vmap
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences,rule30_step

ROOT=Path('runs/rule30_gap')

def dataset(ntrain=32):
    x=all_sequences(8)
    ids=torch.randperm(256,generator=torch.Generator().manual_seed(20261121))
    train=x[ids[:ntrain]];held=x[ids[ntrain:]]
    padded=torch.nn.functional.pad(train,(1,1)).long()
    patterns=4*padded[:,:-2]+2*padded[:,1:-1]+padded[:,2:]
    counts=torch.bincount(patterns.flatten(),minlength=8)
    assert (counts>0).all()
    long=torch.randint(0,2,(64,100),generator=torch.Generator().manual_seed(73191)).float()
    return dict(train=train,heldout=held,long=long,train_ids=ids[:ntrain],heldout_ids=ids[ntrain:],pattern_counts=counts)

def run(a):
    torch.set_num_threads(1)
    out=ROOT/(f'{a.kind}_{a.size}'+(f'_n{a.ntrain}' if a.ntrain!=32 else ''))
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    s,e,d=(4,8,32) if a.size=='small' else (8,16,128)
    init='positive0.5' if a.kind=='logic' else 'default'
    configs=[dict(kind=a.kind,s=s,e=e,d=d,seed=i,init=init) for i in range(8)]
    models=[make(**c) for c in configs];template=models[0]
    keys=list(template.state_dict())
    params=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in models])) for k in keys])
    opt=torch.optim.Adam(params,lr=.003)
    data=dataset(a.ntrain);targets={k:rule30_step(data[k]) for k in ['train','heldout','long']}
    torch.save(data,out/'data.pt')
    plan=dict(configs=configs,parameters=sum(p.numel() for p in template.parameters()),lr=.003,optimizer='Adam',weight_decay=0,
              batch_size=a.ntrain,loss='MSE',data_seed=20261121,steps=a.steps,eval_every=250,
              gap_definition='Train errors = 0 and >=1% error on held-out length8 or length100 screen, at five consecutive checks spanning1000 updates.',
              pattern_counts=data['pattern_counts'].tolist(),evaluation=f'{256-a.ntrain} unseen length8 strings and fixed64x100 sequences are monitoring sets.')
    start=0;streak=torch.zeros(8,dtype=torch.long);qualified=set()
    if a.resume:
        ck=torch.load(out/'latest.pt',weights_only=True)
        for p,v in zip(params,ck['params']):p.data.copy_(v)
        opt.load_state_dict(ck['optimizer']);start=ck['step'];streak=ck['streak'];qualified=set(ck['qualified'])
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    def forward(x):return vmap(lambda ps:functional_call(template,dict(zip(keys,ps)),(x,)))(tuple(params))
    @torch.no_grad()
    def evaluate(step):
        errors={};losses={}
        for k in targets:
            p=forward(data[k]);errors[k]=((p>=.5)!=targets[k].bool()).sum((1,2));losses[k]=(p-targets[k]).square().mean((1,2))
        gap=(errors['train']==0)&((errors['heldout'].float()/targets['heldout'].numel()>=.01)|(errors['long']>=64))
        streak.copy_(torch.where(gap,streak+1,0))
        for i in range(8):
            if streak[i]>=5:qualified.add(i)
        rows=[dict(seed=i,train_errors=int(errors['train'][i]),heldout_errors=int(errors['heldout'][i]),long_errors=int(errors['long'][i]),
                   train_mse=float(losses['train'][i]),heldout_mse=float(losses['heldout'][i]),long_mse=float(losses['long'][i]),gap_streak=int(streak[i])) for i in range(8)]
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,trials=rows,qualified=sorted(qualified)))+'\n')
        torch.save(dict(step=step,params=[p.detach().clone() for p in params]),out/f'step_{step:06d}.pt')
        torch.save(dict(step=step,params=[p.detach().clone() for p in params],optimizer=opt.state_dict(),streak=streak,qualified=sorted(qualified)),out/'latest.pt')
        print(a.kind,a.size,step,'train-perfect',int((errors['train']==0).sum()),'gaps',int(gap.sum()),'sustained',sorted(qualified),flush=True)
        return rows
    if not a.resume:evaluate(0)
    for step in range(start+1,a.steps+1):
        opt.zero_grad();p=forward(data['train']);loss=(p-targets['train']).square().mean((1,2)).sum()
        if not torch.isfinite(loss):raise FloatingPointError(step)
        loss.backward();opt.step()
        if step%250==0:rows=evaluate(step)
    if a.steps%250:rows=evaluate(a.steps)
    (out/'summary.json').write_text(json.dumps(dict(plan=plan,step=a.steps,qualified=sorted(qualified),final=rows),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['logic','mlp'],required=True);p.add_argument('--size',choices=['small','large'],required=True)
    p.add_argument('--steps',type=int,default=5000);p.add_argument('--ntrain',type=int,choices=[16,32,64],default=32);p.add_argument('--resume',action='store_true');run(p.parse_args())
