"""Verify paired heads, unchanged source features, and distribution-matched shuffle."""
import torch
from models.ca_transfer_adder import CATransferAdder,SOURCE
from models.learned_universal_ca import LearnedUniversalCA
from models.serial_addition import data
from models.universal_ca import UniversalCA
from analysis.serial_addition import cell_bounds
from analysis.symbolic_distillation import exact_tree,Q


def main():
    torch.set_num_threads(1);models={k:CATransferAdder(k,0) for k in ['random','learned','wsp','shuffled']}
    for m in models.values():
        assert sum(p.numel() for p in m.parameters())==104
        assert all(p.requires_grad for p in m.parameters())
        assert torch.equal(m.cell.head_weights,models['random'].cell.head_weights)
    a=models['learned'].cell.clause_weights;b=models['shuffled'].cell.clause_weights
    assert torch.equal(a.sort(1).values,b.sort(1).values) and not torch.equal(a,b)
    source=LearnedUniversalCA();ck=torch.load(SOURCE,weights_only=True)
    source.load_state_dict(dict(zip(source.state_dict(),[v[1] for v in ck['params']])))
    x=torch.rand(64,3);x=torch.cat([x,torch.ones(64,8)],1)
    assert torch.equal(models['learned'].cell.representations(x),source.decoder.representations(x))
    assert torch.equal(models['wsp'].cell.representations(x),UniversalCA().decoder.representations(x))
    d=data()
    for m in models.values():
        (m(d['train'])-d['train_y']).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # Test-only constructed heads verify that the constant-input certificate path
    # handles a known exact adder. These heads are never used by the experiment.
    witness=CATransferAdder('wsp',0)
    with torch.no_grad():
        for pattern in range(8):
            total=pattern.bit_count()
            witness.cell.head_weights[pattern,0]=total%2
            witness.cell.head_weights[pattern,1]=total//2
        assert torch.equal(witness(d['train']),d['train_y'])
    weights={k:exact_tree(v.tolist()) for k,v in witness.state_dict().items()}
    for pattern in range(8):
        a,b,h=(pattern>>2)&1,(pattern>>1)&1,pattern&1;total=a+b+h
        decision,nxt=cell_bounds('logic',weights,a,b,(Q(h),Q(h)))
        assert nxt==(Q(total//2),Q(total//2))
        assert decision[0]>0 if total%2 else decision[1]<0
    print('PASS:104 parameters each, paired fresh heads, exact source features, shuffled marginals, finite recurrent gradients')


if __name__=='__main__':main()
