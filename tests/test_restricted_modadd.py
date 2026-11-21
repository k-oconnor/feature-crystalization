import torch
import tempfile
from pathlib import Path
from nrn.nn.blocks import LukasiewiczChannelAndBlock, LukasiewiczChannelOrBlock
from nrn.nn.predicates import Predicates
from models.restricted_nrn import RestrictedNRN
from experiments.restricted_modadd import data, objective, run


def main():
    torch.manual_seed(9)
    m=RestrictedNRN(6,9,clause_scale=.5,outputs=3,straight_through=True).double()
    a=LukasiewiczChannelAndBlock(1,6,9,6,'out_features',Predicates([str(i) for i in range(6)]),'and').double()
    o=LukasiewiczChannelOrBlock(1,9,3,9,'out_features',a,'or').double()
    with torch.no_grad():
        a.mask.copy_(torch.arange(6).expand(1,9,6))
        o.mask.copy_(torch.arange(9).expand(1,3,9))
        a.weights.copy_(m.clause_weights.unsqueeze(0))
        o.weights.copy_(m.head_weights.unsqueeze(0))
    x=torch.rand(11,6,dtype=torch.float64)
    actual=m(x)
    expected=o(a(x)).reshape(11,3)
    torch.testing.assert_close(actual,expected)
    v=torch.randn_like(actual)
    (actual*v).sum().backward()
    (expected*v).sum().backward()
    torch.testing.assert_close(m.clause_weights.grad,a.weights.grad.squeeze(0))
    torch.testing.assert_close(m.head_weights.grad,o.weights.grad.squeeze(0))
    # A fully specified logical circuit must solve the complete mod-3 table.
    m=RestrictedNRN(6,9,outputs=3)
    with torch.no_grad():
        m.clause_weights.zero_()
        m.head_weights.zero_()
        for a in range(3):
            for b in range(3):
                j=3*a+b
                m.clause_weights[a,j]=1
                m.clause_weights[3+b,j]=1
                m.head_weights[j,(a+b)%3]=1
    x,y,_,_=data(p=3)
    assert torch.equal(m(x).argmax(1),y)
    x,y,ids,sizes=data()
    assert ids.unique().numel()==9409 and sizes==(4704,2352,2353)
    assert torch.equal((x[:,:97].argmax(1)+x[:,97:].argmax(1))%97,y)
    assert sum(p.numel() for p in RestrictedNRN(194,344,outputs=97).parameters())==100104
    for loss in ['ce_logit','balanced_mse']:
        p=torch.full((8,97),.25,requires_grad=True)
        objective(p,y[:8],loss).backward()
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    with tempfile.TemporaryDirectory(prefix='modadd_resume_') as folder:
        root=Path(folder)
        base=dict(seed=7,clause_scale=.02,head_mass=1.,lr=.0001,loss='ce_logit',steps=30,checkpoint_every=10)
        run(dict(base,out=str(root/'full')))
        run(dict(base,steps=10,out=str(root/'prefix')))
        run(dict(base,resume_from=str(root/'prefix/checkpoint_000010.pt'),out=str(root/'resumed')))
        a=torch.load(root/'full/checkpoint_000030.pt',weights_only=True)
        b=torch.load(root/'resumed/checkpoint_000030.pt',weights_only=True)
        for key in a['model']:
            torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
        torch.testing.assert_close(a['rng'],b['rng'],rtol=0,atol=0)
        torch.testing.assert_close(a['activations'],b['activations'],rtol=0,atol=0)
    print('PASS: multiclass package semantics/gradients; exact mod-3 circuit; split/labels; 100,104 parameters; losses; exact resume')


if __name__=='__main__':
    main()
