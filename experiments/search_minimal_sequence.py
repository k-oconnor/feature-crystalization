"""Vectorized independent random-start learning trials, with ordinary Adam.

Losses sum across trials and average within trials: gradients match separate runs.
Shared minibatch schedule is independent of model initialization. Success requires
three successive 250-step checks, then full fixed/fresh million-bit validation.
"""
import argparse,json,time
from pathlib import Path
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.sequence_rule30 import SequenceLogic,rule30_step,elementary_step
from models.sequence_mlp import SequenceMLP
from experiments.sequence_transition import SOURCE,measure

def make(kind,s,e,d,seed,init):
    torch.manual_seed(seed)
    if kind=='logic':
        positive=init.startswith('positive')
        scale=None if init=='fan' else float(init.removeprefix('positive'))
        m=SequenceLogic(state=s,encoder_clauses=e,decoder_clauses=d,encoder_scale=scale,decoder_scale=scale)
        if positive:
            with torch.no_grad():
                m.encoder.head_weights.abs_();m.decoder.head_weights.abs_()
        return m
    m=SequenceMLP(state=s,encoder_hidden=e,decoder_hidden=d)
    if init=='active_bias':
        with torch.no_grad():
            m.encoder.hidden.bias.fill_(.1);m.decoder.hidden.bias.fill_(.1)
    return m

def run(a):
    torch.set_num_threads(1)
    out=Path(a.out)
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    inits=a.inits.split(',')
    configs=[dict(kind=a.kind,s=a.state,e=a.encoder,d=a.decoder,seed=seed,init=init) for init in inits for seed in range(a.seeds)]
    models=[make(**c) for c in configs];template=models[0]
    keys=list(dict(template.named_parameters()))
    params=nn.ParameterList([nn.Parameter(torch.stack([dict(m.named_parameters())[key].detach() for m in models])) for key in keys])
    optimizer=torch.optim.Adam(params,lr=a.lr)
    def forward(x):
        return vmap(lambda ps: functional_call(template,dict(zip(keys,ps)),(x,)))(tuple(params))
    n=len(models);count=sum(p.numel() for p in template.parameters())
    data=torch.load(SOURCE/'data.pt',weights_only=True);x=data['train'];y=elementary_step(x,a.rule)
    target_fn=lambda x:elementary_step(x,a.rule)
    g=torch.Generator().manual_seed(7191)
    monitor=torch.randint(0,2,(64,100),generator=torch.Generator().manual_seed(24681)).float()
    target=target_fn(monitor)
    streak=torch.zeros(n,dtype=torch.long);solved=set();first=0;started=time.time()
    plan=dict(rule=a.rule,configs=configs,parameters=count,lr=a.lr,max_steps=a.steps,batch_size=128,loss='MSE',
        seed_schedule=7191,success='3 consecutive train+64x100 perfect evaluations, 250 steps apart; then fixed and fresh million-bit validation',
        initialization_note='Random weights, no labels used in initialization. active_bias sets ReLU hidden biases to +0.1 to avoid initially dead single units.')
    if a.resume:
        ck=torch.load(out/'latest.pt',weights_only=True)
        for p,q in zip(params,ck['params']):p.data.copy_(q)
        optimizer.load_state_dict(ck['optimizer']);g.set_state(ck['shuffle_rng']);streak=ck['streak'];solved=set(ck['solved']);first=ck['step']
        prior=json.loads((out/'plan.json').read_text())
        assert prior['configs']==configs and prior['lr']==a.lr and prior.get('rule',30)==a.rule
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    fresh=torch.randint(0,2,(1000,1000),generator=torch.Generator().manual_seed(931777)).float()
    def save(step):
        torch.save(dict(step=step,params=[p.detach() for p in params],optimizer=optimizer.state_dict(),shuffle_rng=g.get_state(),streak=streak,solved=list(solved)),out/'latest.pt')
    @torch.no_grad()
    def evaluate(step):
        p=forward(x);tr=((p>=.5)!=y.bool()).sum((1,2))
        q=forward(monitor);te=((q>=.5)!=target.bool()).sum((1,2))
        good=(tr==0)&(te==0);streak.copy_(torch.where(good,streak+1,0))
        rows=[]
        for i in range(n):
            rows.append(dict(trial=i,train_errors=int(tr[i]),monitor_errors=int(te[i]),streak=int(streak[i])))
            if streak[i]>=3 and i not in solved:
                model=make(**configs[i]);model.load_state_dict({k:p[i].detach().clone() for k,p in zip(keys,params)})
                fixed=measure(model,data['test1000'],target_fn=target_fn);new=measure(model,fresh,target_fn=target_fn)
                if fixed['bit_errors']==new['bit_errors']==0:
                    solved.add(i)
                    torch.save(dict(rule=a.rule,step=step,config=configs[i],model=model.state_dict(),representations={k:model.snapshot(v,rule=a.rule) for k,v in data['probes'].items()}),out/f'winner_{i:03d}.pt')
                    result=dict(trial=i,step=step,parameters=count,config=configs[i],fixed=fixed,fresh=new)
                    with (out/'winners.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        row=dict(step=step,trials=rows,solved=sorted(solved),seconds=time.time()-started)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(a.kind,count,'step',step,'solved',len(solved),'/',n,'train-perfect',int((tr==0).sum()),'best errors',int(tr.min()),int(te.min()),flush=True)
    if not a.resume:evaluate(0)
    for base in range(first,a.steps,2):
        for offset,ids in enumerate(torch.randperm(256,generator=g).split(128),1):
            optimizer.zero_grad();p=forward(x[ids]);loss=(p-y[ids]).square().mean((1,2)).sum()
            if not torch.isfinite(loss):raise FloatingPointError(base)
            loss.backward();optimizer.step();step=base+offset
            if step%250==0:
                evaluate(step);save(step)
        if len(solved)==n:break
    if step%250:evaluate(step)
    save(step)
    (out/'summary.json').write_text(json.dumps(dict(plan=plan,completed_steps=step,successful_trials=sorted(solved),successes=len(solved),trials=n),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['logic','mlp'],required=True)
    p.add_argument('--state',type=int,default=1);p.add_argument('--encoder',type=int,default=1);p.add_argument('--decoder',type=int,default=2)
    p.add_argument('--seeds',type=int,default=8);p.add_argument('--inits',required=True);p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--steps',type=int,default=5000);p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--rule',type=int,default=30)
    a=p.parse_args();run(a)
