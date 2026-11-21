"""Check the baseline's matched architecture and recurrent evaluation semantics."""
import torch
from models.sequence_mlp import SequenceMLP
from models.sequence_rule30 import rule30_step
from analysis.dissect_sequence_transition import truncated

def main():
    torch.set_num_threads(2);torch.manual_seed(0)
    m=SequenceMLP()
    assert sum(p.numel() for p in m.parameters())==100000
    x=torch.randint(0,2,(4,8)).float()
    p=m(x)
    assert p.shape==x.shape
    with torch.no_grad():
        torch.testing.assert_close(p,torch.cat([m(x[:2]),m(x[2:])]))
        torch.testing.assert_close(p,truncated(m,x,8))
    (m(x)-rule30_step(x)).square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 and torch.isfinite(p.grad).all() for p in m.parameters())
    print('PASS: 100000 parameters, output shapes, batch isolation, recurrence and gradients')

if __name__=='__main__':main()
