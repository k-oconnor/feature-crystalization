"""Continue all three guarded native CNF seeds with unchanged training settings."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from experiments.cnf_comparison import trial


def main():
    root = Path('runs/cnf_extended')
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'plan.json').exists():
        raise FileExistsError(root)
    configs = []
    for seed in [2, 3, 4]:
        source = (Path('runs/cnf_comparison/cnf_native_temperature_ce_guard')
                  if seed == 2 else Path(f'runs/cnf_replication/cnf_native_guard_s{seed}'))
        c = json.loads((source / 'config.json').read_text())
        checkpoint = source / 'step_050000.pt'
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        c.update(out=str(root / f'cnf_native_guard_s{seed}'), steps=500000,
                 resume_from=str(checkpoint), checkpoint_every=10000)
        configs.append(c)
    (root / 'plan.json').write_text(json.dumps(dict(
        configs=configs,
        selection='Extend the promising guarded native CNF condition, retaining all three existing seeds, after observing their 50k results.',
        continuation='Restore weights, AdamW moments/counters and RNG at 50k. Target 500k total updates. No change to loss, learning rate, weight decay, gates, initialization or shared split.',
        monitoring='Evaluate every 100 updates; save every 10k and the first perfect held-out checkpoint. Track first perfection and subsequent failures, not just best accuracy.',
        scope='Exploratory continuation on one fixed split. No early stopping at first success.'
    ), indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(trial, configs))


if __name__ == '__main__':
    main()
