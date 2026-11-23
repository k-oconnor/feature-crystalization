"""Improve fitting while preserving signed weighted AND/OR forward equations."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

LOSSES=['ce','temperature_ce','balanced_mse','temperature_ce_guard']


class SemanticOR(nn.Module):
    def __init__(self, gradient='true', seed=2):
        super().__init__()
        self.gradient=gradient
        torch.manual_seed(seed)
        torch.randperm(2809)
        self.embedding=nn.Embedding(53,128)
        self.w=nn.Parameter(torch.empty(256,128).uniform_(-.006,.006))
        self.v=nn.Parameter(torch.empty(128,53).uniform_(-2/128,2/128))

    def clamp(self,z):
        if self.gradient=='true':
            return z.clamp(0,1)
        return z.clamp(0,1).detach()+(z-z.detach())

    def stages(self,x):
        x=self.embedding(x).sigmoid().flatten(1)
        z=x@self.w+1-self.w.clamp(min=0).sum(0)
        h=self.clamp(z)
        q=h@self.v+(-self.v).clamp(min=0).sum(0)
        return self.clamp(q),z,h,q

    def forward(self,x):
        return self.stages(x)[0]

    @torch.no_grad()
    def calibrate_head(self,x):
        # Positive column scaling preserves literal polarity and the OR formula.
        mean=self.stages(x)[3].mean(0)
        self.v.mul_((1/53)/mean.clamp(min=1e-8))


def objective(p,q,y,kind):
    if kind=='balanced_mse':
        positive=p.gather(1,y[:,None]).squeeze(1)
        negative=(p.square().sum(1)-positive.square())/(p.shape[1]-1)
        return .5*((positive-1).square()+negative).mean()
    temperature=1. if kind=='ce' else .1
    loss=F.cross_entropy(p/temperature,y)
    if kind=='temperature_ce_guard':
        # Auxiliary objective only: the inference network remains exactly OR.
        loss=loss+(q-1).relu().square().mean()
    return loss


def run(c, model=None, loss_function=objective):
    torch.set_num_threads(1)
    d=torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    m=SemanticOR(c['gradient'],c['seed']) if model is None else model
    if c['initialization']=='class_prior':
        m.calibrate_head(d['X_train'])
    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.03)
    first_step=0
    history=[]
    first={}
    elapsed_before=0.
    if c.get('resume_from'):
        source=Path(c['resume_from'])
        saved=torch.load(source,weights_only=False)
        for key in ['seed','initialization','gradient','loss','lr','normal_form','polarity']:
            if c.get(key)!=saved['config'].get(key):
                raise ValueError(f'Resume changed {key}')
        first_step=saved['step']
        if c['steps']<=first_step:
            raise ValueError('Continuation must extend the checkpoint')
        m.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        prior=[json.loads(s) for s in (source.parent/'metrics.jsonl').read_text().splitlines()]
        history=[r for r in prior if r['step']<first_step]
        elapsed_before=next(r['elapsed'] for r in prior if r['step']==first_step)
        for split in ['train','heldout']:
            r=next((r for r in prior if r['step']<=first_step and r[split+'_errors']==0),None)
            if r is not None:
                first[split]=r['step']
        c=dict(c,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),resume_step=first_step)
    out=Path(c['out'])
    out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists():
        raise FileExistsError(out)
    c=dict(c,parameters=sum(p.numel() for p in m.parameters()),torch=torch.__version__,
           weight_decay=.03,batch='full',temperature=1. if c['loss']=='ce' else (.1 if 'ce' in c['loss'] else None),
           overshoot_coefficient=1. if c['loss']=='temperature_ce_guard' else 0.)
    (out/'config.json').write_text(json.dumps(c,indent=2))
    start=time.perf_counter()
    def save(step,name):
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),config=c,step=step),out/name)
    with (out/'metrics.jsonl').open('w',buffering=1) as f:
        for row in history:
            f.write(json.dumps(row)+'\n')
        for step in range(first_step,c['steps']+1):
            if step>first_step:
                opt.zero_grad()
                p,z,h,q=m.stages(d['X_train'])
                loss=loss_function(p,q,d['y_train'],c['loss'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{out}, {step}')
                loss.backward()
                opt.step()
            if step%100==0 or step==c['steps']:
                row=dict(step=step,elapsed=elapsed_before+time.perf_counter()-start)
                with torch.no_grad():
                    for split in ['train','heldout']:
                        p,z,h,q=m.stages(d['X_'+split]);y=d['y_'+split]
                        errors=(p.argmax(1)!=y).sum().item()
                        row.update({split+'_errors':errors,split+'_accuracy':1-errors/len(y),
                                    split+'_loss':loss_function(p,q,y,c['loss']).item()})
                        if errors==0 and split not in first:
                            first[split]=step
                            save(step,'first_'+split+'.pt')
                        if split=='train':
                            positive=p.gather(1,y[:,None]).squeeze(1)
                            row.update(output_saturation=((p==0)|(p==1)).float().mean().item(),
                                output_upper=(q>=1).float().mean().item(),
                                output_lower=(q<=0).float().mean().item(),
                                output_undershoot=(-q).relu().mean().item(),
                                output_overshoot=(q-1).relu().mean().item(),
                                output_mean=p.mean().item(),
                                positive_truth_mean=positive.mean().item(),
                                negative_truth_mean=((p.sum(1)-positive)/52).mean().item(),
                                top_tie_fraction=((p==p.max(1,keepdim=True).values).sum(1)>1).float().mean().item(),
                                hidden_saturation=((h==0)|(h==1)).float().mean().item(),
                                prediction_classes=p.argmax(1).unique().numel())
                    row['weight_norm']=sum(p.square().sum().item() for p in m.parameters())**.5
                f.write(json.dumps(row)+'\n')
            if step%c.get('checkpoint_every',1000)==0 or step==c['steps']:
                save(step,f'step_{step:06d}.pt')
        result=dict(config=c,first_perfect=first,final=row)
        (out/'summary.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(run=out.name,first=first,train=row['train_accuracy'],heldout=row['heldout_accuracy'])),flush=True)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=10000)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--root',default='runs/or_semantics_fit')
    a=ap.parse_args()
    root=Path(a.root)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[dict(seed=2,initialization=init,gradient=grad,loss=loss,lr=lr,steps=a.steps,
                  out=str(root/f'{init}_{grad}_{loss}_lr{lr:g}'))
             for init,grad,loss,lr in itertools.product(['standard','class_prior'],['true','ste'],LOSSES,[.00003,.0003])]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        invariant='Shared sigmoid embedding; tied AND and signed OR, both clipped to [0,1]; no free biases, no linear output replacement, no logit conversion. Argmax of OR truth values is the prediction.',
        initialization='Standard prior head weights vs positive column rescaling using unlabeled training inputs to mean OR support 1/53. All parameters remain trainable.',
        losses='CE(p), CE(p/0.1), balanced truth MSE, CE(p/0.1)+mean(relu(q-1)^2). Temperature and guard change the objective, not the forward truth values.',
        gradient='True clamp versus identity STE at both gates.',
        scope='Single-seed exploratory fitting screen. Compare loss values only within the same objective; rank by fitting and saturation before extending and replicating. No absence of grokking conclusion at 10k.'),indent=2))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run,configs))


if __name__=='__main__':
    main()
