"""Verify continuation is numerically identical to uninterrupted training."""
import tempfile
from pathlib import Path
import torch
from experiments.train_restricted import run


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='nrn_resume_') as folder:
        root = Path(folder)
        base = dict(seed=21, clause_scale=.06, head_mass=1., straight_through=False,
                    lr=.0001, steps=30, checkpoint_every=10, ntrain=64)
        run(dict(base, out=str(root/'full')))
        run(dict(base, steps=10, out=str(root/'prefix')))
        run(dict(base, resume_from=str(root/'prefix/checkpoint_000010.pt'), out=str(root/'resumed')))
        a = torch.load(root/'full/checkpoint_000030.pt', weights_only=True)
        b = torch.load(root/'resumed/checkpoint_000030.pt', weights_only=True)
        for key in a['model']:
            torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
        for key in ('rng', 'activations', 'outputs'):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    print('PASS: resumed weights, activations, predictions and RNG match uninterrupted training exactly')
