"""Bounded learned-embedding logic comparator for the published MLP control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from models.restricted_nrn import RestrictedNRN, RestrictedCNF


class LogicClassifier(nn.Module):
    def __init__(self, scale, normal_form='dnf'):
        super().__init__()
        self.embedding = nn.Embedding(53, 128)
        if normal_form not in ('dnf', 'cnf'):
            raise ValueError(normal_form)
        gate_class = RestrictedCNF if normal_form == 'cnf' else RestrictedNRN
        self.logic = gate_class(inputs=256, clauses=128, outputs=53,
                                   clause_scale=scale, head_mass=2., straight_through=False)

    def features(self, x):
        return self.embedding(x).sigmoid().flatten(1)

    def forward(self, x):
        return self.logic(self.features(x))


def run(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    # Match upstream's RNG consumption before constructing the embedding.
    torch.randperm(53 * 53)
    form = cfg.get('normal_form', 'dnf')
    model = LogicClassifier(cfg['scale'], form)
    split = torch.load('runs/mlp_grokking_control/grokking/split.pt', weights_only=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    out = Path(cfg['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'config.json').exists():
        raise FileExistsError(out)
    cfg = dict(cfg, parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__,
               normal_form=form,
               architecture=('shared sigmoid embedding(53,128), OR(256,128), AND(128,53)' if form == 'cnf'
                             else 'shared sigmoid embedding(53,128), AND(256,128), OR(128,53)'),
               loss='cross entropy on logit(truth, eps=1e-6)', gradient='true clamp',
               data='exact saved MLP split', batch='full', head_mass=2.)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    start = time.time()
    first = {}
    def save(step, name):
        torch.save(dict(step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                        rng=torch.get_rng_state(), config=cfg), out / name)
    with (out / 'metrics.jsonl').open('w', buffering=1) as log:
        for step in range(cfg['steps'] + 1):
            if step:
                opt.zero_grad()
                pred = model(split['X_train'])
                loss = F.cross_entropy(torch.logit(pred, eps=1e-6), split['y_train'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(step)
                loss.backward()
                opt.step()
            if step % 100 == 0 or step == cfg['steps']:
                row = dict(step=step, elapsed=time.time()-start)
                with torch.no_grad():
                    for label in ['train', 'heldout']:
                        pred = model(split['X_' + label])
                        target = split['y_' + label]
                        row[label+'_loss'] = F.cross_entropy(torch.logit(pred, eps=1e-6), target).item()
                        row[label+'_accuracy'] = (pred.argmax(1) == target).float().mean().item()
                        row[label+'_errors'] = (pred.argmax(1) != target).sum().item()
                        row[label+'_saturation'] = ((pred==0)|(pred==1)).float().mean().item()
                        if row[label+'_errors'] == 0 and label not in first:
                            first[label] = step
                            save(step, 'first_'+label+'.pt')
                    h = model.logic.representations(model.features(split['X_train']))
                    row['hidden_saturation'] = ((h==0)|(h==1)).float().mean().item()
                    row['weight_norm'] = sum(p.square().sum().item() for p in model.parameters())**.5
                log.write(json.dumps(row)+'\n')
            if step % cfg.get('checkpoint_every', 1000) == 0 or step == cfg['steps']:
                save(step, f'step_{step:06d}.pt')
        result = dict(config=cfg, first_perfect=first, final=row)
        (out/'summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--root', default='runs/logic_grokking_control')
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    configs = [dict(seed=2, scale=s, lr=lr, wd=wd, steps=args.steps, out=str(root/f'run_{i:02d}'))
               for i,(s,lr,wd) in enumerate(itertools.product([.006,.012],[.0003,.003,.03],[.03,5.]))]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        purpose='Exploratory learnability screen, not a negative test of grokking at 10k steps.',
        comparison='Same split, targets, shared embedding dimensions, full batch, AdamW; logic needs bounded inputs and truth-to-logit output conversion.',
        selection='Heldout is monitored for exploration; not an untouched final test. Confirm promising settings across fresh seeds/splits.'),indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, configs))


if __name__ == '__main__':
    main()
