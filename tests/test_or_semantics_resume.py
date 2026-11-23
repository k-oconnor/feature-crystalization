import json
from pathlib import Path
import tempfile
import torch
from experiments.or_semantics_fit import run
from tests.test_activation_resume import equal


def main():
    source=Path('runs/or_semantics_fit/standard_true_temperature_ce_guard_lr0.0003')
    c=json.loads((source/'config.json').read_text())
    with tempfile.TemporaryDirectory(prefix='or_resume_',dir='runs') as tmp:
        c.update(out=tmp,steps=10000,resume_from=str(source/'step_009000.pt'))
        run(c)
        a=torch.load(Path(tmp)/'step_010000.pt',weights_only=False)
        b=torch.load(source/'step_010000.pt',weights_only=False)
        for key in ['model','optimizer','rng']:
            equal(a[key],b[key])
    print('PASS: guarded OR 9k->10k continuation reproduces every model/optimizer/RNG tensor bitwise')


if __name__=='__main__':
    main()
