"""Wait for screening, then extend two configs per loss to 200k steps.

Selection uses final training accuracy, with training loss as tie-breaker.
Validation and reserved-test labels are not used for this selection.
"""
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from experiments.restricted_modadd import run


if __name__ == '__main__':
    source = Path('runs/restricted_modadd_v1')
    root = Path('runs/restricted_modadd_200k')
    root.mkdir(parents=True, exist_ok=True)
    print('Waiting for 24 screening runs; then continue two per loss to 200000 steps.', flush=True)
    while True:
        summary = source/'summary.jsonl'
        lines = summary.read_text().splitlines() if summary.exists() else []
        results = []
        for line in lines:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # Writer may be midway through its last line.
        if len(results)==24:
            break
        error = source/'errors.log'
        if error.exists() and 'Traceback' in error.read_text():
            raise RuntimeError('Screening failed; inspect its errors.log')
        time.sleep(15)
    configs = []
    for loss in ('ce_logit','balanced_mse'):
        candidates = [r for r in results if r['cfg']['loss']==loss]
        candidates.sort(key=lambda r:(-r['final']['train_acc'],r['final']['train_loss']))
        for result in candidates[:2]:
            c = result['cfg']
            checkpoint = Path(c['out'])/f"checkpoint_{result['final']['step']:06d}.pt"
            configs.append(dict(c, steps=200000, checkpoint_every=2000,
                                resume_from=str(checkpoint.resolve()), out=str(root/Path(c['out']).name)))
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        selection='Two per loss by final training accuracy, then training loss.',
        test_evaluated=False), indent=2))
    print('Selected '+json.dumps(configs), flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run,c) for c in configs]
        for future in as_completed(futures):
            result = future.result()
            with (root/'summary.jsonl').open('a') as f:
                f.write(json.dumps(result)+'\n')
