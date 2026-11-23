"""Replay an archived CNF interval to verify its objective and optimizer resume."""
import json
from pathlib import Path
import tempfile
import torch
from experiments.cnf_comparison import trial
from tests.test_activation_resume import equal


def main():
    source = Path('runs/cnf_comparison/cnf_native_temperature_ce_guard')
    c = json.loads((source / 'config.json').read_text())
    with tempfile.TemporaryDirectory(prefix='cnf_resume_', dir='runs') as tmp:
        c.update(out=tmp, steps=50000, resume_from=str(source / 'step_045000.pt'))
        trial(c)
        a = torch.load(Path(tmp) / 'step_050000.pt', weights_only=False)
        b = torch.load(source / 'step_050000.pt', weights_only=False)
        for key in ['model', 'optimizer', 'rng']:
            equal(a[key], b[key])
    print('PASS: guarded native CNF 45k->50k reproduces model/optimizer/RNG bitwise')


if __name__ == '__main__':
    main()
