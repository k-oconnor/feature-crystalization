"""One constructed, fixed-weight network for all 256 elementary CA rules.

Rule bits are inputs (000 through 111), never weights. The shared recurrent
encoder copies the current cell into one scalar state in each scan direction.
"""
import torch
from models.sequence_rule30 import SequenceLogic
from models.restricted_nrn import RestrictedNRN


class UniversalCA(SequenceLogic):
    def __init__(self):
        super().__init__(state=1,encoder_clauses=1,decoder_clauses=8)
        self.decoder=RestrictedNRN(inputs=11,clauses=8,outputs=1)
        with torch.no_grad():
            self.encoder.clause_weights.copy_(torch.tensor([[1.],[0.]]))
            self.encoder.head_weights.fill_(1.)
            self.decoder.clause_weights.zero_()
            for pattern in range(8):
                for position,shift in enumerate([2,1,0]):
                    self.decoder.clause_weights[position,pattern]=1 if (pattern>>shift)&1 else -1
                self.decoder.clause_weights[3+pattern,pattern]=1
            self.decoder.head_weights.fill_(1.)
        self.requires_grad_(False)

    def forward(self,x,rule_bits):
        if rule_bits.ndim==1:rule_bits=rule_bits.unsqueeze(0).expand(len(x),-1)
        if rule_bits.shape!=(len(x),8):raise ValueError('Expected eight rule bits per sequence')
        features=torch.cat([self.features(x),rule_bits[:,None,:].expand(-1,x.shape[1],-1)],-1)
        return self.decoder(features.reshape(-1,11)).reshape_as(x)


def encode_rules(rules):
    return ((torch.as_tensor(rules,dtype=torch.long)[...,None]>>torch.arange(8))&1).float()
