"""CA decoder feature transfer to a causal, output-supervised serial adder."""
from pathlib import Path
import torch
from models.restricted_nrn import RestrictedNRN
from models.serial_addition import SerialAdder
from models.universal_ca import UniversalCA
from models.learned_universal_ca import LearnedUniversalCA

SOURCE=Path('runs/learn_all_rules/logic_w8/step_100000.pt')


class RuleEnabledCell(RestrictedNRN):
    def forward(self,x):
        # Enable every rule bit; feature responses are retained, not their old OR head.
        return super().forward(torch.cat([x,x.new_ones((*x.shape[:-1],8))],-1))


class CATransferAdder(SerialAdder):
    def __init__(self,condition='random',seed=0):
        torch.nn.Module.__init__(self);self.kind='logic';self.state=1
        torch.manual_seed(seed)
        self.cell=RuleEnabledCell(inputs=11,clauses=8,outputs=2,clause_scale=.25)
        # Identical fresh heads for each paired seed across all conditions.
        with torch.no_grad():self.cell.head_weights.abs_()
        if condition=='random':return
        if condition=='wsp':weights=UniversalCA().decoder.clause_weights.detach().clone()
        elif condition in ['learned','shuffled']:
            ck=torch.load(SOURCE,weights_only=True);source=LearnedUniversalCA('logic',8)
            source.load_state_dict(dict(zip(source.state_dict(),[p[1] for p in ck['params']])))
            weights=source.decoder.clause_weights.detach().clone()
            if condition=='shuffled':
                g=torch.Generator().manual_seed(80591+seed)
                # Independent permutations per input row preserve exact marginal weights.
                weights=torch.stack([row[torch.randperm(8,generator=g)] for row in weights])
        else:raise ValueError(condition)
        with torch.no_grad():self.cell.clause_weights.copy_(weights)
