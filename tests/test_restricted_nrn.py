import itertools
import torch
from models.restricted_nrn import RestrictedNRN, rule30, clamp01
from nrn.nn.blocks import LukasiewiczChannelAndBlock, LukasiewiczChannelOrBlock
from nrn.nn.predicates import Predicates


def main():
    torch.manual_seed(42)
    m = RestrictedNRN(inputs=5, clauses=7, clause_scale=.8, head_mass=3, straight_through=True).double()
    a = LukasiewiczChannelAndBlock(1, 5, 7, 5, 'out_features', Predicates(list('abcde')), 'and').double()
    o = LukasiewiczChannelOrBlock(1, 7, 1, 7, 'out_features', a, 'or').double()
    with torch.no_grad():
        a.mask.copy_(torch.arange(5).expand(1, 7, 5))
        o.mask.copy_(torch.arange(7).reshape(1, 1, 7))
        a.weights.copy_(m.clause_weights.unsqueeze(0))
        o.weights.copy_(m.head_weights.unsqueeze(0))
    x = torch.rand(13, 5, dtype=torch.float64)
    expected = o(a(x)).reshape(-1)
    actual = m(x)
    torch.testing.assert_close(actual, expected)
    v = torch.randn(13, dtype=torch.float64)
    (actual * v).sum().backward()
    (expected * v).sum().backward()
    torch.testing.assert_close(m.clause_weights.grad, a.weights.grad.squeeze(0))
    torch.testing.assert_close(m.head_weights.grad, o.weights.grad.squeeze(0))
    # Explicit three-clause circuit implements all eight Rule-30 cases.
    m = RestrictedNRN(3, 3)
    with torch.no_grad():
        m.clause_weights.copy_(torch.tensor([[-1., -1., 1.], [1., 0., -1.], [0., 1., -1.]]))
        m.head_weights.fill_(1.)
    x = torch.tensor(list(itertools.product([0., 1.], repeat=3)))
    torch.testing.assert_close(m(x), rule30(x, [0, 1, 2]))
    assert sum(p.numel() for p in RestrictedNRN().parameters()) == 100000
    t = torch.tensor([-.5, .3, 1.5], requires_grad=True)
    clamp01(t, False).sum().backward()
    torch.testing.assert_close(t.grad, torch.tensor([0., 1., 0.]))
    t.grad = None
    clamp01(t, True).sum().backward()
    torch.testing.assert_close(t.grad, torch.ones(3))
    print('PASS: package forward AND weight gradients; clamp derivative modes; exact Rule-30 circuit; 100,000 parameters')


if __name__ == '__main__':
    main()
