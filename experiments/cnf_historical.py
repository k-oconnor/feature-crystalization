"""Matched CNF revisit of the original modulo-53 DNF fitting screen."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from experiments.logic_grokking_control import run


def main():
    root = Path('runs/cnf_historical')
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'plan.json').exists():
        raise FileExistsError(root)
    original = json.loads(Path('runs/logic_grokking_control/plan.json').read_text())
    configs = [dict(c, normal_form='cnf', steps=50000, checkpoint_every=10000,
                    out=str(root / Path(c['out']).name)) for c in original['configs']]
    (root / 'plan.json').write_text(json.dumps(dict(
        configs=configs,
        comparison='Change only DNF to native CNF. Preserve source seeds, initial tensors, split, logit CE, true clamp gradients, AdamW settings and parameter count. Compare archived DNF at the matched 10k budget; CNF receives an additional exploratory 40k.',
        selection='Rerun all 12 original settings; no selection within the historical screen.',
        scope='A 50k fitting screen, not a negative grokking test. Review fitting and stability before longer training and additional seeds.',
        archived_controls='runs/logic_grokking_control/plan.json',
        workers=2
    ), indent=2))
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, configs))


if __name__ == '__main__':
    main()
