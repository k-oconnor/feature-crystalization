"""Queue unchanged CNF continuations after the active 500k runs finish."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from experiments.cnf_comparison import trial


def continue_when_ready(c):
    source = Path(c['resume_from']).parent
    print(f"Seed {c['seed']}: waiting for completed 500k source", flush=True)
    while True:
        try:
            summary = json.loads((source / 'summary.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(10)
            continue
        if summary['final']['step'] != 500000:
            raise ValueError(f'Unexpected source completion: {source}')
        if not Path(c['resume_from']).exists():
            raise FileNotFoundError(c['resume_from'])
        break
    print(f"Seed {c['seed']}: resuming 500k -> 1.5M", flush=True)
    return trial(c)


def main():
    root = Path('runs/cnf_long')
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'plan.json').exists():
        raise FileExistsError(root)
    configs = []
    for seed in [2, 3, 4]:
        source = Path(f'runs/cnf_extended/cnf_native_guard_s{seed}')
        c = json.loads((source / 'config.json').read_text())
        for key in ['source_sha256', 'resume_step']:
            c.pop(key, None)
        c.update(out=str(root / f'cnf_native_guard_s{seed}'), steps=1500000,
                 resume_from=str(source / 'step_500000.pt'), checkpoint_every=10000)
        configs.append(c)
    (root / 'plan.json').write_text(json.dumps(dict(
        configs=configs,
        selection='User requested 1.5M total updates for all three guarded native CNF seeds while the 500k continuations were still running (approximately 218k).',
        continuation='Wait for each completed 500k summary, then restore its final weights, AdamW state and RNG. All model, objective, optimizer and data settings unchanged.',
        monitoring='Evaluate every 100 updates; checkpoint every 10k and first perfect held-out result. Continue to 1.5M even after success; retain source histories.',
        scope='Exploratory continuation on the same shared split. A finite budget without success does not establish that this architecture cannot grok.'
    ), indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(continue_when_ready, configs))


if __name__ == '__main__':
    main()
