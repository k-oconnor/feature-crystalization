"""Matched activation-only comparison with free affine layers and raw logits."""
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

ACTIVATIONS = ['relu', 'clipped', 'ste_clipped']


class ActivationMLP(nn.Module):
    def __init__(self, activation, seed=2):
        super().__init__()
        self.activation = activation
        torch.manual_seed(seed)
        torch.randperm(2809)
        self.embedding = nn.Embedding(53, 128)
        self.fc1 = nn.Linear(256, 128)
        self.readout = nn.Linear(128, 53)

    def stages(self, x, true_gradient=False):
        z = self.fc1(self.embedding(x).flatten(1))
        if self.activation == 'relu':
            h = z.relu()
        elif self.activation == 'clipped' or true_gradient:
            h = z.clamp(0, 1)
        else:
            h = z.clamp(0, 1).detach() + (z-z.detach())
        return self.readout(h), z, h

    def forward(self, x):
        return self.stages(x)[0]

    @torch.no_grad()
    def calibrate(self, x):
        # Same label-free per-unit transform for all three activations.
        z = self.fc1(self.embedding(x).flatten(1))
        scale = .5 / z.std(0, unbiased=False).clamp(min=1e-6)
        self.fc1.weight.mul_(scale[:, None])
        self.fc1.bias.copy_((self.fc1.bias-z.mean(0))*scale)


def run(c, model=None):
    torch.set_num_threads(1)
    d = torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    m = ActivationMLP(c['activation'],c['seed']) if model is None else model
    if c['init'] == 'calibrated':
        m.calibrate(d['X_train'])
    opt = torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.03)
    first_step = 0
    history = []
    first = {}
    training_wall = training_cpu = elapsed_before = 0.
    if c.get('resume_from'):
        source = Path(c['resume_from'])
        saved = torch.load(source,weights_only=False)
        for key in ['activation','seed','lr','init','bias_mode']:
            if c.get(key) != saved['config'].get(key):
                raise ValueError(f'Resume changed {key}')
        first_step = saved['step']
        if c['steps'] <= first_step:
            raise ValueError('Continuation must exceed the saved step')
        m.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        if any(g['lr'] != c['lr'] or g['weight_decay'] != .03 for g in opt.param_groups):
            raise ValueError('Unexpected saved optimizer settings')
        previous = [json.loads(s) for s in (source.parent/'metrics.jsonl').read_text().splitlines()]
        history = [r for r in previous if r['step'] < first_step]
        last = next(r for r in previous if r['step']==first_step)
        training_wall,training_cpu = last['training_wall_seconds'],last['training_cpu_seconds']
        elapsed_before = last['elapsed']
        for split in ['train','heldout']:
            for threshold in [.99,1.]:
                r=next((r for r in previous if r['step']<=first_step and r[split+'_accuracy']>=threshold),None)
                if r is not None:
                    first[f'{split}_{threshold}']={k:r[k] for k in ['step','training_wall_seconds','training_cpu_seconds']}
        c=dict(c,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),resume_step=first_step)
    out = Path(c['out'])
    out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists():
        raise FileExistsError(out)
    c = dict(c,parameters=sum(p.numel() for p in m.parameters()),torch=torch.__version__,
             batch='full',weight_decay=.03,threads=1,split='original seed-2 MLP split')
    (out/'config.json').write_text(json.dumps(c,indent=2))
    start = time.perf_counter()
    def save(step,name):
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        step=step,config=c),out/name)
    with (out/'metrics.jsonl').open('w',buffering=1) as f:
        for row in history:
            f.write(json.dumps(row)+'\n')
        for step in range(first_step,c['steps']+1):
            if step>first_step:
                wall, cpu = time.perf_counter(),time.process_time()
                opt.zero_grad()
                loss = F.cross_entropy(m(d['X_train']),d['y_train'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{out}, step {step}')
                loss.backward()
                opt.step()
                training_wall += time.perf_counter()-wall
                training_cpu += time.process_time()-cpu
            interval = 10 if step<=1000 else 100
            if step%interval==0 or step==c['steps']:
                row = dict(step=step,elapsed=elapsed_before+time.perf_counter()-start,
                           training_wall_seconds=training_wall,training_cpu_seconds=training_cpu)
                with torch.no_grad():
                    for split in ['train','heldout']:
                        logits,z,h=m.stages(d['X_'+split])
                        y=d['y_'+split]
                        errors=(logits.argmax(1)!=y).sum().item()
                        acc=1-errors/len(y)
                        row.update({split+'_loss':F.cross_entropy(logits,y).item(),
                                    split+'_accuracy':acc,split+'_errors':errors})
                        for threshold in [.99,1.]:
                            key=f'{split}_{threshold}'
                            if acc>=threshold and key not in first:
                                first[key]=dict(step=step,training_wall_seconds=training_wall,
                                                training_cpu_seconds=training_cpu)
                                save(step,'first_'+key+'.pt')
                        if split=='train':
                            row.update(hidden_low=(z<=0).float().mean().item(),
                                hidden_high=(z>=1).float().mean().item(),
                                hidden_variance=h.var(0,unbiased=False).mean().item(),
                                constant_units=(h.var(0,unbiased=False)<1e-12).sum().item(),
                                preactivation_rms=z.square().mean().sqrt().item())
                    row['weight_norms']={name:p.norm().item() for name,p in m.named_parameters()}
                    row['gradient_norms']={name:p.grad.norm().item() for name,p in m.named_parameters() if p.grad is not None}
                if step%1000==0:
                    # Probe actual versus surrogate gradient on fixed training examples.
                    x,y=d['X_train'][:256],d['y_train'][:256]
                    g=torch.autograd.grad(F.cross_entropy(m(x),y),tuple(m.parameters()))
                    t=torch.autograd.grad(F.cross_entropy(m.stages(x,true_gradient=True)[0],y),tuple(m.parameters()))
                    g,t=torch.cat([a.flatten() for a in g]),torch.cat([a.flatten() for a in t])
                    row['true_surrogate_gradient_cosine']=F.cosine_similarity(g,t,dim=0).item()
                    row['true_gradient_norm']=t.norm().item()
                    row['surrogate_gradient_norm']=g.norm().item()
                f.write(json.dumps(row)+'\n')
            if step%c.get('checkpoint_every',1000)==0 or step==c['steps']:
                save(step,f'step_{step:06d}.pt')
        result=dict(config=c,first_observed=first,final=row)
        (out/'summary.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(run=out.name,first=first,train=row['train_accuracy'],heldout=row['heldout_accuracy'])),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--root',default='runs/activation_comparison')
    args=p.parse_args()
    root=Path(args.root)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[dict(activation=act,seed=seed,lr=lr,init=init,steps=args.steps,
                  out=str(root/f'{init}_{act}_lr{lr:g}_s{seed}'))
             for init,seed,lr,act in itertools.product(['native','calibrated'],[2,3,4],[.003,.03],ACTIVATIONS)]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        hypothesis='Bounded forward activations and identity surrogate derivatives may alter fit, generalization and weight growth independently of logic semantics.',
        matched='Same 46,517-parameter embedding/affine/ReLU-width/linear-head architecture; free biases, unbounded embedding, raw output logits; identical initial tensors within each seed/init group.',
        calibration='Training inputs only: each hidden preactivation mean zero, standard deviation 0.5, same transformation for all activations.',
        timing='Concurrent runs: training wall and process CPU times exclude evaluation/checkpointing. Use separate isolated benchmark for per-update cost.',
        interpretation='Three paired initialization seeds, one shared data split and one task. Censored first-fit times remain missing rather than treating budget as success.'),indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,configs))


if __name__=='__main__':
    main()
