import itertools
import torch
from models.sequence_rule30 import SequenceLogic, all_sequences, rule30_step


def main():
    torch.set_num_threads(2)
    # Independent truth table including open-boundary edge cells.
    table={(1,1,1):0,(1,1,0):0,(1,0,1):0,(1,0,0):1,
           (0,1,1):1,(0,1,0):1,(0,0,1):1,(0,0,0):0}
    for length in [1,2,3,8]:
        x=all_sequences(length)
        expected=[]
        for row in x.int().tolist():
            padded=[0]+row+[0]
            expected.append([table[tuple(padded[i:i+3])] for i in range(length)])
        torch.testing.assert_close(rule30_step(x),torch.tensor(expected).float())
    assert len(all_sequences(8))==256 and all_sequences(8).unique(dim=0).shape[0]==256
    model=SequenceLogic()
    assert sum(p.numel() for p in model.parameters())==99992
    # Explicit exact circuit: encoder remembers the last encountered bit;
    # decoder implements three DNF clauses. Used only in tests, never training.
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
        model.encoder.clause_weights[0,0]=1
        model.encoder.head_weights[0,0]=1
        l,c,r=0,model.state,model.state+1
        model.decoder.clause_weights[l,:3]=torch.tensor([-1.,-1.,1.])
        model.decoder.clause_weights[c,:3]=torch.tensor([1.,0.,-1.])
        model.decoder.clause_weights[r,:3]=torch.tensor([0.,1.,-1.])
        model.decoder.head_weights[:3,0]=1
        for length in [1,2,3,8,100,1000]:
            x=all_sequences(length) if length<=8 else torch.randint(0,2,(4,length)).float()
            torch.testing.assert_close(model(x),rule30_step(x),rtol=0,atol=0)
    # Batch splitting must not alter state or create cross-example leakage.
    torch.manual_seed(1)
    m=SequenceLogic(state=4,encoder_clauses=8,decoder_clauses=16)
    x=torch.rand(6,9)
    with torch.no_grad():
        torch.testing.assert_close(m(x),torch.cat([m(x[:3]),m(x[3:])]))
    # Both trainable encoder and decoder participate in autodiff.
    (m(x)-rule30_step((x>.5).float())).square().mean().backward()
    for block in [m.encoder,m.decoder]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
        assert sum(p.grad.abs().sum() for p in block.parameters())>0
    print('PASS: exhaustive boundary-aware targets; exact gate circuit at lengths 1..1000; batch isolation; gradients; 99,992 parameters')


if __name__=='__main__':
    main()
