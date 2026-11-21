"""Continue the nine pilot trajectories without restarting optimization."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from experiments.train_restricted import run
from experiments.restricted_grokking import classify


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='runs/restricted_grokking_v1')
    ap.add_argument('--root', default='runs/restricted_grokking_200k')
    ap.add_argument('--steps', type=int, default=200000)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    configs = []
    for path in sorted(Path(args.source).glob('n*/result.json')):
        r = json.loads(path.read_text())
        checkpoint = path.parent / f"checkpoint_{r['final']['step']:06d}.pt"
        configs.append(dict(r['cfg'], steps=args.steps, checkpoint_every=2000, test=False,
                            resume_from=str(checkpoint.resolve()), out=str(root/path.parent.name)))
    if len(configs) != 9:
        raise SystemExit('Expected all nine completed pilot runs')
    (root/'plan.json').write_text(json.dumps(dict(configs=configs, target_steps=args.steps,
        continuation='Preserve weights, optimizer, RNG, dataset and probe; no early stopping.',
        checkpoint_interval=2000), indent=2))
    print(f'Continuing {len(configs)} trajectories to {args.steps} steps', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, c) for c in configs]
        for future in as_completed(futures):
            result = future.result()
            curve = [json.loads(line) for line in (Path(result['cfg']['out'])/'metrics.jsonl').read_text().splitlines()]
            result['grokking'] = classify(curve)
            with (root/'summary.jsonl').open('a') as f:
                f.write(json.dumps(result)+'\n')
            print(json.dumps(result), flush=True)
