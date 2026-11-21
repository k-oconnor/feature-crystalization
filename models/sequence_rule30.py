"""Rule-30 sequence task with shared recurrent Lukasiewicz logic gates.

Paper-task adaptation: all length-8 strings -> one full Rule-30 update;
open boundaries; test on random length-100 and length-1000 sequences.
Architecture replacement: a bidirectional shared AND->OR encoder and an
AND->OR decoder. All preceding/following bits can affect each prediction.
There is no oracle three-cell window, MIC, mask search, prune/grow or boosting.
"""
import torch
from torch import nn
from torch.nn import functional as F
from models.restricted_nrn import RestrictedNRN


def rule30_step(x):
    left = F.pad(x[:, :-1], (1, 0))
    right = F.pad(x[:, 1:], (0, 1))
    return (left.bool() ^ (x.bool() | right.bool())).to(x.dtype)


def elementary_step(x,rule=30):
    """Wolfram numbering, zero boundaries; the rule integer indexes 000..111."""
    if not 0<=rule<=255:raise ValueError('Expected an elementary rule in 0..255')
    left=F.pad(x[:,:-1],(1,0)).long()
    right=F.pad(x[:,1:],(0,1)).long()
    index=4*left+2*x.long()+right
    return ((rule >> index)&1).to(x.dtype)


def all_sequences(length=8):
    integers = torch.arange(2**length)
    shifts = torch.arange(length-1, -1, -1)
    return ((integers[:, None] >> shifts) & 1).float()


class SequenceLogic(nn.Module):
    def __init__(self, state=32, encoder_clauses=64, decoder_clauses=1452,
                 encoder_scale=None, decoder_scale=None, head_mass=1.):
        super().__init__()
        self.state = state
        self.encoder = RestrictedNRN(inputs=state+1, clauses=encoder_clauses, outputs=state,
            clause_scale=encoder_scale if encoder_scale is not None else 4/(state+1),
            head_mass=head_mass, straight_through=False)
        self.decoder = RestrictedNRN(inputs=2*state+1, clauses=decoder_clauses,
            clause_scale=decoder_scale if decoder_scale is not None else 4/(2*state+1),
            head_mass=head_mass, straight_through=False)

    def context(self, x):
        if x.ndim != 2 or x.shape[1] < 1:
            raise ValueError('Expected nonempty [batch, sequence_length] input')
        left, right = [], []
        h = x.new_zeros((len(x), self.state))
        for i in range(x.shape[1]):
            left.append(h)
            # Current cell is excluded from its own left context.
            h = self.encoder(torch.cat([x[:, i:i+1], h], dim=1)).reshape(len(x), self.state)
        h = x.new_zeros((len(x), self.state))
        for i in range(x.shape[1]-1, -1, -1):
            right.append(h)
            h = self.encoder(torch.cat([x[:, i:i+1], h], dim=1)).reshape(len(x), self.state)
        return torch.stack(left, dim=1), torch.stack(right[::-1], dim=1)

    def features(self, x):
        left, right = self.context(x)
        return torch.cat([left, x.unsqueeze(-1), right], dim=-1)

    def forward(self, x, cell_chunk=4096):
        features = self.features(x).reshape(-1, 2*self.state+1)
        return torch.cat([self.decoder(batch) for batch in features.split(cell_chunk)]).reshape_as(x)

    @torch.no_grad()
    def snapshot(self, x, rule=30):
        features = self.features(x)
        flat = features.reshape(-1, features.shape[-1])
        return dict(input=x, context_features=features,
            clause_activations=torch.cat([self.decoder.representations(batch) for batch in flat.split(4096)]),
            output=self(x), target=elementary_step(x,rule))
