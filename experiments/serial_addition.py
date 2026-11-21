"""Random-start addition; supervise sum outputs only, never latent carry."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.serial_addition import SerialAdder,data

def run(a):
    torch.set_num_threads(1);out=Path('runs/serial_addition')/(f'{a.kind}_w{a.width}'+('_signed' if a.init=='signed' else ''))
    if out.exists() and not a.resume:raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    models=[]
    for seed in range(8):torch.manual_seed(seed);models.append(SerialAdder(a.kind,a.width,init=a.init))
    template=models[0];keys=list(template.state_dict())
    ps=nn.ParameterList([nn.Parameter(torch.stack([m.state_dict()[k] for m in models])) for k in keys]);opt=torch.optim.Adam(ps,lr=.003)
    d=data();torch.save(d,out/'data.pt')
    plan=dict(kind=a.kind,width=a.width,state=1,seeds=list(range(8)),parameters=sum(p.numel() for p in template.parameters()),lr=.003,
              steps=a.steps,loss='MSE on sum bits only',batch_size=192,training='192 of256 four-bit operand pairs; LSB-first; one zero-input overflow step',
              init=('signed-uniform scale.5; '+a.init+' heads') if a.kind=='logic' else 'default PyTorch Linear',eval_every=250)
    start=0
    if a.resume:
        ck=torch.load(out/'latest.pt',weights_only=True);start=ck['step']
        for p,q in zip(ps,ck['params']):p.data.copy_(q)
        opt.load_state_dict(ck['optimizer'])
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    def forward(x):return vmap(lambda z:functional_call(template,dict(zip(keys,z)),(x,)))(tuple(ps))
    @torch.no_grad()
    def evaluate(step):
        errors={};seq={}
        for key in ['train','held','long']:
            wrong=(forward(d[key])>=.5)!=d[key+'_y'].bool();errors[key]=wrong.sum((1,2));seq[key]=wrong.any(2).sum(1)
        rows=[dict(seed=i,**{k+'_errors':int(v[i]) for k,v in errors.items()},**{k+'_sequence_errors':int(v[i]) for k,v in seq.items()}) for i in range(8)]
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,trials=rows))+'\n')
        ck=dict(step=step,params=[p.detach().clone() for p in ps]);torch.save(ck,out/f'step_{step:06d}.pt');torch.save(dict(**ck,optimizer=opt.state_dict()),out/'latest.pt')
        print(a.kind,a.width,step,'train perfect',int((errors['train']==0).sum()),'long perfect',int((errors['long']==0).sum()),'best train',int(errors['train'].min()),flush=True)
        return rows
    if not a.resume:evaluate(0)
    for step in range(start+1,a.steps+1):
        opt.zero_grad();loss=(forward(d['train'])-d['train_y']).square().mean((1,2)).sum();loss.backward();opt.step()
        if step%250==0:rows=evaluate(step)
    (out/'summary.json').write_text(json.dumps(dict(plan=plan,step=a.steps,final=rows),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['logic','mlp'],required=True);p.add_argument('--width',type=int,default=16);p.add_argument('--steps',type=int,default=10000);p.add_argument('--init',choices=['positive','signed'],default='positive');p.add_argument('--resume',action='store_true');run(p.parse_args())
