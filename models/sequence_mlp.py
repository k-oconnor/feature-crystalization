"""Parameter-matched MLP blocks in the same sequence recurrence as SequenceLogic."""
import torch
from torch import nn
from models.sequence_rule30 import SequenceLogic, rule30_step, elementary_step


class MLPBlock(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.hidden=nn.Linear(inputs,hidden)
        self.output=nn.Linear(hidden,outputs)

    def representations(self,x):
        return torch.relu(self.hidden(x))

    def forward(self,x):
        return torch.sigmoid(self.output(self.representations(x)))


class SequenceMLP(SequenceLogic):
    def __init__(self,state=32,encoder_hidden=64,decoder_hidden=1429):
        # Preserve context()/features()/forward(), without initializing unused gates.
        nn.Module.__init__(self)
        self.state=state
        self.encoder=MLPBlock(state+1,encoder_hidden,state)
        self.decoder=MLPBlock(2*state+1,decoder_hidden,1)

    @torch.no_grad()
    def snapshot(self,x,rule=30):
        f=self.features(x)
        return dict(input=x,context_features=f,
            hidden_activations=torch.cat([self.decoder.representations(z) for z in f.reshape(-1,2*self.state+1).split(4096)]),
            output=self(x),target=elementary_step(x,rule))
