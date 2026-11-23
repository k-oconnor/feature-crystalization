"""Replicate the promising guarded native CNF condition on two additional seeds."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from experiments.cnf_comparison import trial


def main():
    root=Path('runs/cnf_replication')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[dict(seed=seed,initialization='standard',gradient='true',loss='temperature_ce_guard',lr=.0003,
                  normal_form='cnf',polarity='native',output_guard='below_zero',steps=50000,checkpoint_every=5000,
                  out=str(root/f'cnf_native_guard_s{seed}')) for seed in [3,4]]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        selection='Exploratory follow-up chosen after guarded native CNF seed 2 reached about 64% held-out accuracy at 13.8k updates.',
        purpose='Check the same CNF learning setup on two additional initialization seeds, retaining the original split.',
        scope='These are CNF replications, not additional seed-matched DNF comparisons. No change to model, loss, optimizer, data or 50k budget.'),indent=2))
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(trial,configs))


if __name__=='__main__':
    main()
