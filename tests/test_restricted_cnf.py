import torch
from models.restricted_nrn import RestrictedCNF
from experiments.logic_grokking_control import LogicClassifier


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2)
    dnf = LogicClassifier(.006)
    torch.manual_seed(2)
    cnf = LogicClassifier(.006, 'cnf')
    for a, b in zip(dnf.parameters(), cnf.parameters()):
        assert torch.equal(a, b)
    m = RestrictedCNF(inputs=3, clauses=4, outputs=2).double()
    with torch.no_grad():
        m.clause_weights.uniform_(-1, 1)
        m.head_weights.uniform_(-1, 1)
    x = torch.rand(9, 3, dtype=torch.float64)
    w, v = m.clause_weights, m.head_weights
    literals = torch.where(w >= 0, x[:, :, None], 1-x[:, :, None])
    h = (literals * w.abs()).sum(1).clamp(0, 1)
    head_literals = torch.where(v >= 0, h[:, :, None], 1-h[:, :, None])
    expected = (1-((1-head_literals)*v.abs()).sum(1)).clamp(0, 1)
    torch.testing.assert_close(m(x), expected)
    m(x).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    print('PASS: native CNF literal equations, finite gradients, identical DNF/CNF initialization')


if __name__ == '__main__':
    main()
