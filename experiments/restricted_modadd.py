"""Fully connected logical mod-97 addition: 194 -> 344 -> 97 (100,104 weights).

Shared AND clauses feed every OR head. This is the multiclass extension of
the restricted Rule-30 network, with true clamp gradients and no masks.
50% train; the remaining half is divided into validation and reserved test.
"""
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import torch
from torch.nn import functional as F
from models.restricted_nrn import RestrictedNRN


def data(p=97, seed=0):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    x = torch.cat([F.one_hot(a, p), F.one_hot(b, p)], dim=1).float()
    y = (a+b) % p
    order = torch.randperm(p*p, generator=torch.Generator().manual_seed(seed))
    nt = p*p // 2
    nv = (p*p-nt) // 2
    return x[order], y[order], order, (nt, nv, p*p-nt-nv)


def objective(p, target, loss):
    if loss == 'ce_logit':
        # Same truth-to-logit conversion as centaur-nrn. Plain CE on [0,1]
        # scores has a severely bounded confidence range for 97 classes.
        return F.cross_entropy(torch.special.logit(p, eps=1e-6), target)
    if loss == 'balanced_mse':
        positive = p.gather(1, target[:, None]).squeeze(1)
        negative = (p.square().sum(1)-positive.square())/(p.shape[1]-1)
        return .5*((positive-1).square()+negative).mean()
    raise ValueError(loss)


def run(c):
    torch.set_num_threads(2)
    torch.manual_seed(c['seed'])
    resume = Path(c['resume_from']) if c.get('resume_from') else None
    first_step = 0
    history = []
    elapsed_before = 0
    if resume:
        original = json.loads((resume.parent/'config.json').read_text())
        for key, value in original.items():
            if key not in ('out','steps','checkpoint_every','resume_from') and c.get(key) != value:
                raise ValueError(f'Resume changed training configuration: {key}')
        saved = torch.load(resume, weights_only=True)
        saved_data = torch.load(resume.parent/'data.pt', weights_only=True)
        x,y,ids,sizes = (saved_data[k] for k in ('x','y','ids','sizes'))
        first_step = saved['step']
        if c['steps'] <= first_step:
            raise ValueError('Continuation target must exceed checkpoint step')
        previous = [json.loads(line) for line in (resume.parent/'metrics.jsonl').read_text().splitlines()]
        elapsed_before = next(row['seconds'] for row in previous if row['step']==first_step)
        history = [row for row in previous if row['step']<first_step]
    else:
        x, y, ids, sizes = data(seed=c.get('split_seed', 0))
    nt, nv, _ = sizes
    m = RestrictedNRN(inputs=194, clauses=344, outputs=97,
                      clause_scale=c['clause_scale'], head_mass=c['head_mass'],
                      straight_through=False)
    assert sum(p.numel() for p in m.parameters()) == 100104
    opt = torch.optim.AdamW(m.parameters(), lr=c['lr'], weight_decay=c.get('wd', 0))
    if resume:
        m.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
    out = Path(c['out'])
    if (out/'config.json').exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'config.json').write_text(json.dumps(c, indent=2))
    torch.save(dict(x=x, y=y, ids=ids, sizes=sizes), out/'data.pt')
    probe = saved['probe'] if resume else x[nt:nt+256]
    if history:
        (out/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in history))
    start = time.time()

    @torch.no_grad()
    def evaluate(step):
        outputs = torch.cat([m(batch) for batch in x[:nt+nv].split(256)])
        row = dict(step=step, seconds=elapsed_before+time.time()-start,
            train_acc=(outputs[:nt].argmax(1)==y[:nt]).float().mean().item(),
            val_acc=(outputs[nt:].argmax(1)==y[nt:nt+nv]).float().mean().item(),
            train_loss=objective(outputs[:nt], y[:nt], c['loss']).item(),
            val_loss=objective(outputs[nt:], y[nt:nt+nv], c['loss']).item(),
            hidden_saturation=((m.representations(probe)==0)|(m.representations(probe)==1)).float().mean().item(),
            output_saturation=((outputs==0)|(outputs==1)).float().mean().item(),
            unique_train_predictions=outputs[:nt].argmax(1).unique().numel())
        history.append(row)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        torch.save(dict(step=step, model=m.state_dict(), optimizer=opt.state_dict(),
                        rng=torch.get_rng_state(), probe=probe, activations=m.representations(probe),
                        outputs=m(probe)), out/f'checkpoint_{step:06d}.pt')
        print(json.dumps(dict(run=out.name, **row)), flush=True)

    evaluate(first_step)
    for step in range(first_step+1, c['steps']+1):
        idx = torch.randperm(nt)[:c.get('batch_size',256)]
        opt.zero_grad()
        loss = objective(m(x[idx]), y[idx], c['loss'])
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at step {step}')
        loss.backward()
        opt.step()
        if step % c.get('checkpoint_every',1000) == 0 or step == c['steps']:
            evaluate(step)
    result = dict(cfg=c, params=100104, sizes=sizes, final=history[-1],
                  best_val=max(row['val_acc'] for row in history), test_evaluated=False)
    (out/'result.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--root', default='runs/restricted_modadd_v1')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    settings = itertools.product([.018,.020,.022], [1.,.2], ['ce_logit','balanced_mse'], [.0001,.001])
    configs = [dict(seed=0, split_seed=0, clause_scale=cw, head_mass=hm, lr=lr,
                    loss=loss, wd=0., steps=args.steps, checkpoint_every=1000,
                    out=str(root/f'run_{i:02d}')) for i,(cw,hm,loss,lr) in enumerate(settings)]
    if args.smoke:
        configs = [dict(configs[0], steps=100)]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        architecture='194 inputs -> 344 shared AND clauses -> 97 OR heads',
        parameters=100104, gradient='true clamp',
        purpose='Learnability screen; 20k is not a stopping criterion for grokking.',
        split='4704 train / 2352 validation / 2353 reserved test',
        next='Repeat fitting configurations across seeds, then extend with regularization and longer training.'), indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run,c) for c in configs]
        for future in as_completed(futures):
            result = future.result()
            with (root/'summary.jsonl').open('a') as f:
                f.write(json.dumps(result)+'\n')
