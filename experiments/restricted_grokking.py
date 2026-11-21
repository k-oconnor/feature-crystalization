"""Conditional follow-up: run only after independent-seed learnability succeeds.

No final-test evaluation during this exploratory train/validation sweep.
Snapshots include clause activations, weights, optimizer, and RNG state.
Example: python -m experiments.restricted_grokking --steps 20000 --workers 3
"""
import argparse
import itertools
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiments.train_restricted import run


def classify(curve):
    # A conservative operational definition, not a universal grokking definition:
    # train >=99% and val <80% at 3 consecutive saved checkpoints, followed
    # later by val >=95% at 3 consecutive checkpoints.
    plateau = None
    for i in range(len(curve)-2):
        window = curve[i:i+3]
        if all(r['train_acc'] >= .99 and r['val_acc'] < .8 for r in window):
            plateau = window[-1]['step']
            break
    if plateau is not None:
        for i in range(len(curve)-2):
            window = curve[i:i+3]
            if window[0]['step'] > plateau and all(r['val_acc'] >= .95 for r in window):
                return dict(candidate=True, plateau_end=plateau, generalization=window[0]['step'])
    return dict(candidate=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--root', default='runs/restricted_grokking_v1')
    args = ap.parse_args()
    confirmations = [json.loads(p.read_text()) for p in Path('runs/restricted_v2').glob('confirm_*/result.json')]
    if len(confirmations) != 5 or not all(r['test_acc'] >= .95 and r['final']['train_acc'] >= .99 for r in confirmations):
        raise SystemExit('Learnability gate not passed: require all five independent runs >=99% train, >=95% test.')
    base = confirmations[0]['cfg']
    configs = [dict(base, seed=10, data_seed=4321, test=False, ntrain=nt, wd=wd,
                    checkpoint_every=1000, steps=args.steps, out=str(Path(args.root)/f'n{nt}_wd{wd}'))
               for nt, wd in itertools.product([128,256,512], [0.,.01,.1])]
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        criterion='3 checkpoints train>=.99,val<.8; later 3 checkpoints val>=.95',
        next='Repeat candidates with fresh initialization and data seeds; use test only after selection.'), indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, configs):
            curve = [json.loads(line) for line in (Path(result['cfg']['out'])/'metrics.jsonl').read_text().splitlines()]
            result['grokking'] = classify(curve)
            with (root/'summary.jsonl').open('a') as f:
                f.write(json.dumps(result)+'\n')
            print(json.dumps(result), flush=True)
