"""Independent targets, split integrity, and recurrent gradient checks."""
import torch
from models.accumulator import Accumulator, dataset, encode, labels


def main():
    torch.set_num_threads(1)
    # Reach every register, then exercise every valid instruction.
    commands=[]; operands=[]; expected=[]
    for value in range(16):
        for command, arg in [(0,a) for a in range(16)]+[(1,0),(2,0)]:
            commands.append([0,command]);operands.append([value,arg])
            expected.append([value, (value+arg)&15 if command==0 else value if command==1 else 0])
    c=torch.tensor(commands);a=torch.tensor(operands)
    y,old=labels(c,a)
    decoded=(y.long()*torch.tensor([1,2,4,8])).sum(-1)
    assert torch.equal(decoded,torch.tensor(expected))
    assert torch.equal(old[:,1],a[:,0])
    x=encode(c,a);assert x.shape==(288,2,7)
    d=dataset();assert d['transition_coverage']==288
    signature=lambda split: {tuple(row.flatten().tolist()) for row in split['x']}
    assert not signature(d['train']) & signature(d['held'])
    for kind in ['logic','mlp']:
        torch.manual_seed(0);m=Accumulator(kind,64)
        loss=(m(d['train']['x'][:16])-d['train']['y'][:16]).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        # Memory outputs have no direct targets, yet receive recurrent gradients.
        grad=m.cell.head_weights.grad[:,4:] if kind=='logic' else m.cell.output.weight.grad[4:]
        assert grad.abs().sum()>0
    print('PASS: all288 transitions, independent integer targets, disjoint programs, recurrent gradients')


if __name__=='__main__':main()
