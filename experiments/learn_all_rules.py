"""Learn one shared interpreter for all256 elementary rules, with MLP controls."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.learned_universal_ca import LearnedUniversalCA
from models.universal_ca import encode_rules
from models.sequence_rule30 import all_sequences


def targets(x,rules):
    padded=torch.nn.functional.pad(x,(1,1)).long()
    index=4*padded[:,:-2]+2*padded[:,1:-1]+padded[:,2:]
    return ((rules[:,None]>>index)&1).float()


def dataset():
    seq=all_sequences(8);ids=torch.randperm(256,generator=torch.Generator().manual_seed(20261122))
    result={}
    for key,selected in [('train',ids[:32]),('held',ids[32:])]:
        r=torch.arange(256).repeat_interleave(len(selected));x=seq[selected].repeat(256,1)
        result[key]=dict(x=x,rules=r,bits=encode_rules(r),y=targets(x,r))
    r=torch.arange(256);x=torch.randint(0,2,(256,64),generator=torch.Generator().manual_seed(20261123)).float()
    result['long']=dict(x=x,rules=r,bits=encode_rules(r),y=targets(x,r))
    result['train_sequence_ids']=ids[:32];result['held_sequence_ids']=ids[32:]
    return result


def run(a):
    torch.set_num_threads(1);out=Path(a.out)/f'{a.kind}_w{a.width}'
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);models=[]
    for seed in range(4):torch.manual_seed(seed);models.append(LearnedUniversalCA(a.kind,a.width))
    template=models[0];keys=list(template.state_dict())
    ps=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in models])) for k in keys])
    opt=torch.optim.Adam(ps,lr=.003);g=torch.Generator().manual_seed(17041);start=0
    if a.resume:
        ck=torch.load(out/'latest.pt',weights_only=True);start=ck['step']
        if a.steps<=start:raise ValueError('Target must exceed saved step')
        for p,q in zip(ps,ck['params']):p.data.copy_(q)
        opt.load_state_dict(ck['optimizer']);g.set_state(ck['rng'])
    d=dataset();torch.save(d,out/'data.pt')
    plan=dict(kind=a.kind,width=a.width,seeds=list(range(4)),parameters=sum(p.numel() for p in template.parameters()),
        task='One shared network per seed; all256 rules supplied as8 input bits',
        training='32 fixed length8 strings per rule;8192 examples',held='Remaining224 strings per rule;57344 examples',
        long='One fixed length64 row per rule; monitoring, not untouched final test',
        optimizer='Adam',lr=.003,lr_schedule={'0':.003,'20000':.0003,'50000':.00003,'80000':.000003},steps=a.steps,batch_size=128,loss='MSE on output cells only',
        initialization='random signed clauses with positive heads' if a.kind=='logic' else 'random MLP with hidden biases0.1',
        supervision='No neighbor-state targets, gate targets, or hand-programmed weights; rule bits are legitimate task inputs')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    def forward(x,b):return vmap(lambda p:functional_call(template,dict(zip(keys,p)),(x,b)))(tuple(ps))
    @torch.no_grad()
    def evaluate(step):
        metrics={}
        for name in ['train','held','long']:
            split=d[name];errors=torch.zeros(4,256,dtype=torch.long);sq=torch.zeros(4,dtype=torch.float64)
            for begin in range(0,len(split['x']),256):
                end=begin+256;p=forward(split['x'][begin:end],split['bits'][begin:end]);y=split['y'][begin:end]
                wrong=((p>=.5)!=y.bool()).sum(-1)
                errors.scatter_add_(1,split['rules'][begin:end].expand(4,-1),wrong)
                sq+=(p-y).square().double().sum((1,2))
            metrics[name]=[dict(bit_errors=int(errors[i].sum()),bits=split['y'].numel(),mse=float(sq[i]/split['y'].numel()),
                perfect_rules=int((errors[i]==0).sum()),errors_by_rule=errors[i].tolist()) for i in range(4)]
        rows=[dict(seed=i,**{k:metrics[k][i] for k in metrics}) for i in range(4)]
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,lr=opt.param_groups[0]['lr'],trials=rows))+'\n')
        ck=dict(step=step,params=[p.detach().clone() for p in ps],optimizer=opt.state_dict(),rng=g.get_state())
        torch.save(ck,out/'latest.pt');torch.save(ck,out/f'step_{step:06d}.pt')
        print(a.kind,a.width,step,[(r['train']['bit_errors'],r['held']['perfect_rules'],r['long']['perfect_rules']) for r in rows],flush=True)
        return rows
    if start==0:evaluate(0)
    for step in range(start+1,a.steps+1):
        rate=.003 if step<=20000 else .0003 if step<=50000 else .00003 if step<=80000 else .000003
        for group in opt.param_groups:group['lr']=rate
        ids=torch.randint(len(d['train']['x']),(128,),generator=g);opt.zero_grad()
        loss=(forward(d['train']['x'][ids],d['train']['bits'][ids])-d['train']['y'][ids]).square().mean((1,2)).sum()
        if not torch.isfinite(loss):raise FloatingPointError(step)
        loss.backward();opt.step()
        if step%1000==0 or step==a.steps:rows=evaluate(step)
    (out/'summary.json').write_text(json.dumps(dict(plan=plan,step=a.steps,final=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['logic','mlp'],required=True);p.add_argument('--width',type=int,default=8)
    p.add_argument('--steps',type=int,default=100000);p.add_argument('--out',default='runs/learn_all_rules');p.add_argument('--resume',action='store_true');run(p.parse_args())
