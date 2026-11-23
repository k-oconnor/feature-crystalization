"""Paired ablations of logic's affine constraints and optimization geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ['logic', 'logic_ste', 'raw_head', 'free_head_bias',
            'free_both_biases', 'centered_bias', 'mlp', 'bounded_mlp']


def transparent_clamp(x):
    # Exact clamped forward values; identity surrogate derivative.
    return x.clamp(0, 1).detach() + (x - x.detach())


class Ablation(nn.Module):
    def __init__(self, variant, seed=2):
        super().__init__()
        self.variant = variant
        torch.manual_seed(seed)
        torch.randperm(2809)  # original initialization RNG ordering
        self.embedding = nn.Embedding(53, 128)
        if variant in ['mlp', 'bounded_mlp']:
            self.fc1 = nn.Linear(256, 128)
            self.readout = nn.Linear(128, 53)
        else:
            self.w = nn.Parameter(torch.empty(256,128).uniform_(-.006,.006))
            self.v = nn.Parameter(torch.empty(128,53).uniform_(-2/128,2/128))
            if variant in ['free_both_biases', 'centered_bias']:
                self.bh = nn.Parameter(1-self.w.detach().clamp(min=0).sum(0))
            if variant in ['free_head_bias', 'free_both_biases', 'centered_bias']:
                self.bo = nn.Parameter((-self.v.detach()).clamp(min=0).sum(0))

    def features(self, x):
        e = self.embedding(x)
        return (e if self.variant == 'mlp' else e.sigmoid()).flatten(1)

    def stages(self, x):
        x = self.features(x)
        if self.variant in ['mlp','bounded_mlp']:
            z = self.fc1(x)
            h = z.relu()
            q = self.readout(h)
        else:
            bh = self.bh if hasattr(self,'bh') else 1-self.w.clamp(min=0).sum(0)
            bo = self.bo if hasattr(self,'bo') else (-self.v).clamp(min=0).sum(0)
            z = x @ self.w + bh
            h = z.relu()
            if self.variant == 'logic_no_logit':
                h = z.clamp(0, 1)
            elif self.variant == 'logic_ste_no_logit':
                h = transparent_clamp(z)
            if self.variant == 'logic_ste':
                h = z + (z.clamp(0,1)-z).detach()
            q = h @ self.v + bo
        if self.variant == 'logic_no_logit':
            logits = q.clamp(0, 1)
        elif self.variant == 'logic_ste_no_logit':
            logits = transparent_clamp(q)
        elif self.variant in ['logic','logic_ste']:
            if self.variant == 'logic_ste':
                # Pass gradients through BOTH gate clipping and logit's epsilon guard.
                safe = q + (q.clamp(1e-6,1-1e-6)-q).detach()
                logits = torch.logit(safe)
            else:
                logits = torch.logit(q.clamp(0,1), eps=1e-6)
        else:
            logits = q
        return logits, z, h, q

    def forward(self, x):
        return self.stages(x)[0]


def run(c):
    torch.set_num_threads(1)
    d = torch.load('runs/mlp_grokking_control/grokking/split.pt', weights_only=True)
    m = Ablation(c['variant'], c['seed'])
    if c['variant'] == 'centered_bias':
        with torch.no_grad():
            m.bh.copy_(-(m.features(d['X_train']) @ m.w).mean(0))
    opt = torch.optim.AdamW(m.parameters(), lr=c['lr'], weight_decay=.03)
    out = Path(c['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        raise FileExistsError(out)
    c = dict(c, parameters=sum(p.numel() for p in m.parameters()), weight_decay=.03,
             torch=torch.__version__, batch='full', split='saved MLP seed-2 split',
             metric_interval=100, checkpoint_interval=1000)
    (out/'config.json').write_text(json.dumps(c,indent=2))
    start = time.time()
    first = {}
    best = dict(train=0., heldout=0.)
    def save(step, name):
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),step=step,
                        rng=torch.get_rng_state(),config=c),out/name)
    with (out/'metrics.jsonl').open('w',buffering=1) as f:
        for step in range(c['steps']+1):
            if step:
                opt.zero_grad()
                loss = F.cross_entropy(m(d['X_train']),d['y_train'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{out}: {step}')
                loss.backward()
                opt.step()
            if step%100 == 0 or step==c['steps']:
                row = dict(step=step,elapsed=time.time()-start)
                with torch.no_grad():
                    for split in ['train','heldout']:
                        logits,z,h,q = m.stages(d['X_'+split])
                        y=d['y_'+split]
                        errors=(logits.argmax(1)!=y).sum().item()
                        acc=1-errors/len(y)
                        row.update({split+'_loss':F.cross_entropy(logits,y).item(),
                                    split+'_accuracy':acc,split+'_errors':errors})
                        best[split]=max(best[split],acc)
                        if errors==0 and split not in first:
                            first[split]=step
                            save(step,'first_'+split+'.pt')
                        if split=='train':
                            row.update(hidden_inactive=(z<=0).float().mean().item(),
                                hidden_switching=((z.min(0).values<0)&(z.max(0).values>0)).float().mean().item(),
                                output_outside_unit=((q<=0)|(q>=1)).float().mean().item(),
                                prediction_classes=logits.argmax(1).unique().numel())
                    row['grad_norms']={name:p.grad.norm().item() for name,p in m.named_parameters() if p.grad is not None}
                f.write(json.dumps(row)+'\n')
            if step%1000==0 or step==c['steps']:
                save(step,f'step_{step:06d}.pt')
        result=dict(config=c,first_perfect=first,best=best,final=row)
        (out/'summary.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--root',default='runs/gate_constraint_ablation')
    a=p.parse_args()
    root=Path(a.root)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[dict(variant=v,lr=lr,seed=2,steps=a.steps,out=str(root/f'{v}_lr{lr:g}'))
             for v,lr in itertools.product(VARIANTS,[.0003,.003,.03])]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        scope='Single initialization seed and original fixed split; exploratory optimization ablations, not expressivity impossibility proofs.',
        contrasts=['logic vs logic_ste: same forward, surrogate backward including epsilon guard',
                   'logic vs raw_head: remove output clamp/logit; hidden ReLU is exactly original AND',
                   'raw_head vs free_head_bias: identical initial function, untie output bias',
                   'free_head_bias vs free_both_biases: identical initial function, untie hidden bias',
                   'free_both_biases vs centered_bias: change hidden bias initialization only, using training inputs without labels',
                   'mlp vs bounded_mlp: identical initial parameters, sigmoid embedding only'],
        next='Confirm informative contrasts across initialization seeds; use constructive witnesses to separate capacity from optimization.'),indent=2))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run,configs))


if __name__=='__main__':
    main()
