"""Reproducible train/validation search; final test is reserved for confirmation."""
import argparse
import itertools
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from models.restricted_nrn import RestrictedNRN, dataset


def run(c):
    torch.set_num_threads(2)
    torch.manual_seed(c['seed'])
    resume = Path(c['resume_from']) if c.get('resume_from') else None
    previous = []
    first_step = 0
    elapsed_before = 0
    if resume:
        original = json.loads((resume.parent/'config.json').read_text())
        for key, value in original.items():
            if key not in ('out', 'steps', 'checkpoint_every', 'test', 'resume_from') and c.get(key) != value:
                raise ValueError(f'Resume must preserve training configuration: {key}')
        saved = torch.load(resume, weights_only=True)
        data = torch.load(resume.parent/'data.pt', weights_only=True)
        x, y, relevant, sizes = (data[k] for k in ('x', 'y', 'relevant', 'sizes'))
        first_step = saved['step']
        if c['steps'] <= first_step:
            raise ValueError('Target step must be greater than checkpoint step')
        previous = [json.loads(line) for line in (resume.parent/'metrics.jsonl').read_text().splitlines()]
        elapsed_before = next(r['seconds'] for r in previous if r['step'] == first_step)
        previous = [r for r in previous if r['step'] < first_step]
    else:
        x, y, relevant, sizes = dataset(seed=c.get('data_seed', 1234), ntrain=c.get('ntrain', 1024),
                                       inputs=c.get('inputs', 39))
    nt, nv, _ = sizes
    model = RestrictedNRN(inputs=c.get('inputs', 39), clauses=c.get('clauses', 2500),
                          clause_scale=c['clause_scale'], head_mass=c['head_mass'],
                          straight_through=c.get('straight_through', True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c.get('wd', 0))
    if resume:
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
    out = Path(c['out'])
    if (out / 'config.json').exists():
        raise FileExistsError(f'Refusing to overwrite an existing run: {out}')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(c, indent=2))
    torch.save(dict(x=x, y=y, relevant=relevant, sizes=sizes), out / 'data.pt')
    probe = saved['probe'] if resume else x[nt:nt+256]
    start = time.time()
    history = previous.copy()
    if previous:
        (out/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in previous))
    def evaluate(step):
        with torch.no_grad():
            p = torch.cat([model(batch) for batch in x[:nt+nv].split(256)])
            row = dict(step=step, train_acc=((p[:nt]>.5)==y[:nt].bool()).float().mean().item(),
                       val_acc=((p[nt:]>.5)==y[nt:nt+nv].bool()).float().mean().item(),
                       train_mse=(p[:nt]-y[:nt]).square().mean().item(),
                       val_mse=(p[nt:]-y[nt:nt+nv]).square().mean().item(),
                       seconds=elapsed_before+time.time()-start)
            history.append(row)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            # Both immutable activation snapshots and resumable training state.
            torch.save(dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state(), probe=probe,
                            activations=model.representations(probe), outputs=model(probe)),
                       out/f'checkpoint_{step:06d}.pt')
        return row
    evaluate(first_step)
    for step in range(first_step+1, c['steps']+1):
        idx = torch.randperm(nt)[:256]
        optimizer.zero_grad()
        # MSE on truth values: no extra hard probability clamp killing gradients.
        loss = (model(x[idx])-y[idx]).square().mean()
        loss.backward()
        optimizer.step()
        if step % c.get('checkpoint_every', 250) == 0 or step == c['steps']:
            evaluate(step)
    result = dict(cfg=c, final=history[-1], best_val=max(r['val_acc'] for r in history))
    if c.get('test', False):
        with torch.no_grad():
            p = torch.cat([model(batch) for batch in x[nt+nv:].split(256)])
            result['test_acc'] = ((p>.5)==y[nt+nv:].bool()).float().mean().item()
    (out/'result.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['search', 'confirm'], default='search')
    ap.add_argument('--root', default='runs/restricted_v1')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--config', help='Run a single explicit JSON config instead of a search')
    args = ap.parse_args()
    if args.config:
        print(json.dumps(run(json.loads(Path(args.config).read_text())), indent=2))
        raise SystemExit(0)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.mode == 'search':
        configs = [dict(seed=0, clause_scale=cw, head_mass=hm, lr=lr, steps=args.steps,
                        out=str(root/f'search_{i:02d}'))
                   for i, (cw, hm, lr) in enumerate(itertools.product([.04,.1,.2],[1.,2.],[.0001,.001]))]
    else:
        results = [json.loads(p.read_text()) for p in root.glob('search_*/result.json')]
        winner = max(results, key=lambda r:r['final']['val_acc'])['cfg']
        configs = [dict(winner, seed=s, data_seed=1234+s, steps=args.steps,
                        test=True, out=str(root/f'confirm_{s}')) for s in range(1,6)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run, configs):
            print(json.dumps(r), flush=True)
