"""Transfer the guarded CNF recipe to the original one-hot modulo-97 task."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import torch
from torch import nn
from experiments.cnf_comparison import cnf_objective
from experiments.restricted_modadd import data


class Mod97CNF(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.w = nn.Parameter(torch.empty(194, 344).uniform_(-.006, .006))
        self.v = nn.Parameter(torch.empty(344, 97).uniform_(-2/344, 2/344))

    def stages(self, x):
        z = x @ self.w + (-self.w).clamp(min=0).sum(0)
        h = z.clamp(0, 1)
        q = h @ self.v + 1 - self.v.clamp(min=0).sum(0)
        return q.clamp(0, 1), z, h, q

    def forward(self, x):
        return self.stages(x)[0]


def run(c):
    torch.set_num_threads(1)
    d = torch.load(c['data_path'], weights_only=True)
    x, y = d['x'], d['y']
    nt, nv, _ = d['sizes']
    model = Mod97CNF(c['seed'])
    assert sum(p.numel() for p in model.parameters()) == 100104
    opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['wd'])
    out = Path(c['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        raise FileExistsError(out)
    (out/'config.json').write_text(json.dumps(c, indent=2))
    first = {}
    start = time.perf_counter()

    def save(step, name):
        torch.save(dict(step=step, config=c, model=model.state_dict(),
                        optimizer=opt.state_dict(), rng=torch.get_rng_state()), out/name)

    with (out/'metrics.jsonl').open('w', buffering=1) as f:
        for step in range(c['steps']+1):
            if step:
                opt.zero_grad()
                p, _, _, q = model.stages(x[:nt])
                loss = cnf_objective(p, q, y[:nt], 'temperature_ce_guard')
                if not torch.isfinite(loss):
                    raise FloatingPointError(step)
                loss.backward()
                opt.step()
            if step % c['evaluate_every'] == 0 or step == c['steps']:
                row = dict(step=step, elapsed=time.perf_counter()-start)
                with torch.no_grad():
                    for label, sl in [('train', slice(0, nt)), ('val', slice(nt, nt+nv))]:
                        p, z, h, q = model.stages(x[sl])
                        errors = (p.argmax(1) != y[sl]).sum().item()
                        row.update({label+'_errors': errors, label+'_accuracy': 1-errors/len(y[sl]),
                            label+'_loss': cnf_objective(p, q, y[sl], 'temperature_ce_guard').item()})
                        if errors == 0 and label not in first:
                            first[label] = step
                            save(step, 'first_'+label+'.pt')
                        if label == 'train':
                            row.update(hidden_saturation=((h==0)|(h==1)).float().mean().item(),
                                output_saturation=((p==0)|(p==1)).float().mean().item(),
                                output_undershoot=(-q).relu().mean().item(),
                                prediction_classes=p.argmax(1).unique().numel())
                    row['weight_norm'] = sum(p.square().sum().item() for p in model.parameters())**.5
                f.write(json.dumps(row)+'\n')
            if step % c['checkpoint_every'] == 0 or step == c['steps']:
                save(step, f'step_{step:07d}.pt')
    result = dict(config=c, first_perfect=first, final=row, test_evaluated=False)
    (out/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


def main():
    root = Path('runs/cnf_mod97')
    root.mkdir(parents=True, exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    x, y, ids, sizes = data(seed=0)
    # Verify against the original archived data, including the reserved split.
    archived = torch.load('runs/restricted_modadd_v1/run_00/data.pt', weights_only=True)
    for key, value in [('x', x), ('y', y), ('ids', ids)]:
        assert torch.equal(value, archived[key]), key
    assert tuple(sizes) == tuple(archived['sizes'])
    path = root/'data.pt'
    torch.save(dict(x=x, y=y, ids=ids, sizes=sizes), path)
    configs = [dict(seed=seed, split_seed=0, steps=200000, lr=.0003, wd=.03,
        clause_scale=.006, head_mass=2., temperature=.1, guard_coefficient=1.,
        normal_form='cnf', gradient='true', batch='full', parameters=100104,
        loss='CE(p/0.1)+mean(relu(-q)^2)', evaluate_every=100, checkpoint_every=10000,
        data_path=str(path), data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        out=str(root/f'seed_{seed}')) for seed in [2, 3, 4]]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        task='Original one-hot modulo-97 addition, 194 -> 344 OR -> 97 AND; 4704 train, 2352 validation, 2353 reserved test.',
        transfer='Use the successful modulo-53 CNF recipe: true clamps, tied biases, full-batch AdamW lr0.0003/wd0.03, temperature0.1, mirrored guard coefficient1, W uniform+-0.006 and head uniform+-2/width.',
        differences='No learned embedding; original modulo-97 inputs and width retained. This transfers the whole recipe, not a gate-only matched ablation against the older minibatch/logit-loss runs.',
        scope='Three initialization seeds on the original split. Initial 200k budget; retain optimizer/RNG checkpoints for continuation. Reserved test is not evaluated during exploration.'
    ), indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, configs))


if __name__ == '__main__':
    main()
