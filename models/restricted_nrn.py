"""Two dense logical layers; centaur-nrn signed Lukasiewicz semantics.

No learned connectivity, supervised initialization, pruning, or growth.
Matrix products replace the package's expanded gathers. The default uses
the true clamp derivative; straight_through=True reproduces the package's
nrn.utils.operations.val_clamp derivative. Forward values are identical.
"""
import torch
from torch import nn


def clamp01(x, straight_through=True):
    if straight_through:
        return x - (x.detach() - 1).clamp(min=0) - x.detach().clamp(max=0)
    return x.clamp(0, 1)


def signed_parts(w):
    sign = (w.detach() >= 0).to(w.dtype)
    return w.abs() * sign, w.abs() * (1 - sign)


class RestrictedNRN(nn.Module):
    def __init__(self, inputs=39, clauses=2500, clause_scale=0.06,
                 head_mass=1.0, straight_through=False, outputs=1):
        super().__init__()
        self.clause_weights = nn.Parameter(torch.empty(inputs, clauses))
        self.head_weights = nn.Parameter(torch.empty(clauses, outputs))
        self.straight_through = straight_through
        nn.init.uniform_(self.clause_weights, -clause_scale, clause_scale)
        nn.init.uniform_(self.head_weights, -head_mass / clauses, head_mass / clauses)

    def representations(self, x):
        pos, neg = signed_parts(self.clause_weights)
        return clamp01(1 - ((1 - x) @ pos + x @ neg), self.straight_through)

    def forward(self, x):
        h = self.representations(x)
        pos, neg = signed_parts(self.head_weights)
        return clamp01(h @ pos + (1 - h) @ neg, self.straight_through).squeeze(-1)


class RestrictedCNF(RestrictedNRN):
    """Signed OR clauses followed by AND heads, with identical parameter slots."""
    def representations(self, x):
        pos, neg = signed_parts(self.clause_weights)
        return clamp01(x @ pos + (1 - x) @ neg, self.straight_through)

    def forward(self, x):
        h = self.representations(x)
        pos, neg = signed_parts(self.head_weights)
        return clamp01(1 - ((1 - h) @ pos + h @ neg), self.straight_through).squeeze(-1)


def rule30(x, relevant):
    left, center, right = x[:, relevant].unbind(1)
    return (left.bool() ^ (center.bool() | right.bool())).float()


def dataset(seed=1234, ntrain=1024, nval=2048, ntest=4096, inputs=39):
    g = torch.Generator().manual_seed(seed)
    relevant = torch.randperm(inputs, generator=g)[:3]
    # Unique examples, randomly permuted after torch.unique's sorting.
    count = ntrain + nval + ntest
    x = torch.unique(torch.randint(0, 2, (count * 2, inputs), generator=g), dim=0)
    if len(x) < count:
        raise ValueError('Insufficient unique examples')
    x = x[torch.randperm(len(x), generator=g)[:count]].float()
    y = rule30(x, relevant)
    return x, y, relevant, (ntrain, nval, ntest)
