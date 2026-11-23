import json
from pathlib import Path
import tempfile
import torch
from torch.nn import functional as F
from experiments.cnf_mod97 import Mod97CNF, run
from experiments.cnf_comparison import cnf_objective
from models.restricted_nrn import RestrictedCNF


def main():
    torch.set_num_threads(1)
    model = Mod97CNF(2).double()
    reference = RestrictedCNF(inputs=194, clauses=344, outputs=97).double()
    with torch.no_grad():
        reference.clause_weights.copy_(model.w)
        reference.head_weights.copy_(model.v)
    x = torch.cat([F.one_hot(torch.arange(12), 97), F.one_hot(torch.arange(12)*2, 97)], 1).double()
    p, _, _, q = model.stages(x)
    torch.testing.assert_close(p, reference(x), rtol=1e-10, atol=1e-10)
    targets = torch.arange(12)*3
    torch.testing.assert_close(cnf_objective(p, q, targets, 'temperature_ce_guard'),
        F.cross_entropy(p/.1, targets) + (-q).relu().square().mean())
    # Explicitly exercise recovery outside the output clamp.
    q = torch.tensor([[-.2, .4]], requires_grad=True)
    cnf_objective(q.clamp(0, 1), q, torch.tensor([0]), 'temperature_ce_guard').backward()
    assert q.grad[0, 0] < 0
    with tempfile.TemporaryDirectory(prefix='mod97_smoke_', dir='runs') as tmp:
        c = dict(seed=2, data_path='runs/restricted_modadd_v1/run_00/data.pt',
                 lr=.0003, wd=.03, steps=2, evaluate_every=1, checkpoint_every=1, out=tmp)
        result = run(c)
        assert result['final']['step'] == 2 and not result['test_evaluated']
        checkpoint = torch.load(Path(tmp)/'step_0000002.pt', weights_only=False)
        assert all(k in checkpoint for k in ['model', 'optimizer', 'rng'])
        rows = [json.loads(line) for line in (Path(tmp)/'metrics.jsonl').read_text().splitlines()]
        assert len(rows) == 3 and all('test_accuracy' not in row for row in rows)
    print('PASS: modulo-97 CNF literal semantics, mirrored recovery loss, training/checkpoint smoke')


if __name__ == '__main__':
    main()
