"""Continue two early OR-fitting candidates without changing their objective."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from experiments.or_semantics_fit import run


def main():
    root=Path('runs/or_semantics_extended')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[]
    for loss in ['temperature_ce','temperature_ce_guard']:
        name=f'standard_true_{loss}_lr0.0003'
        source=Path('runs/or_semantics_fit')/name
        c=json.loads((source/'config.json').read_text())
        c.update(out=str(root/name),steps=50000,resume_from=str(source/'step_010000.pt'),checkpoint_every=5000)
        configs.append(c)
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        purpose='Continue two provisional fitting leaders from the standard-initialization subset while the full screen completes.',
        selection='Exploratory selection by 10k training accuracy, not held-out performance; calibration arms not yet complete when chosen.',
        continuation='Restore weights, AdamW moments/counters and RNG. No learning-rate, loss, gradient or semantic changes.',
        scope='Two seed-2 runs, same split, logical AND/OR forward outputs throughout.'),indent=2))
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,configs))


if __name__=='__main__':
    main()
