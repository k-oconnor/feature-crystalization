"""Randomly initialized rule-conditioned sequence networks; no programmed weights."""
import torch
from torch import nn
from models.universal_ca import UniversalCA
from models.restricted_nrn import RestrictedNRN
from models.sequence_mlp import MLPBlock


class LearnedUniversalCA(UniversalCA):
    def __init__(self,kind='logic',width=8):
        nn.Module.__init__(self);self.state=1
        if kind=='logic':
            self.encoder=RestrictedNRN(inputs=2,clauses=1,outputs=1,clause_scale=.25)
            self.decoder=RestrictedNRN(inputs=11,clauses=width,outputs=1,clause_scale=.25)
            # Label-independent initialization used in earlier Rule30 runs.
            with torch.no_grad():
                self.encoder.head_weights.abs_();self.decoder.head_weights.abs_()
        else:
            self.encoder=MLPBlock(2,1,1);self.decoder=MLPBlock(11,width,1)
            with torch.no_grad():
                self.encoder.hidden.bias.fill_(.1);self.decoder.hidden.bias.fill_(.1)
