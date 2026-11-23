"""Check retained forward semantics and the intended gradient-only contrast."""
import torch
from experiments.gate_constraint_ablation import Ablation, transparent_clamp
from experiments.logic_grokking_control import LogicClassifier


def main():
    torch.set_num_threads(1)
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    torch.manual_seed(2)
    torch.randperm(2809)
    original=LogicClassifier(.006)
    exact=Ablation('logic_no_logit')
    ste=Ablation('logic_ste_no_logit')
    with torch.no_grad():
        torch.testing.assert_close(exact(x),original(x),atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(exact(x),ste(x),atol=0,rtol=0)
        for name,w in exact.state_dict().items():
            assert torch.equal(w,ste.state_dict()[name])
        # Saturated gates retain the same truth values in both variants.
        exact.w.mul_(100)
        exact.v.mul_(100)
        ste.load_state_dict(exact.state_dict())
        torch.testing.assert_close(exact(x),ste(x),atol=0,rtol=0)
        assert exact(x).min()>=0 and exact(x).max()<=1
    z=torch.tensor([-2.,.5,2.],requires_grad=True)
    transparent_clamp(z).sum().backward()
    torch.testing.assert_close(z.grad,torch.ones(3))
    z.grad=None
    z.clamp(0,1).sum().backward()
    torch.testing.assert_close(z.grad,torch.tensor([0.,1.,0.]))
    print('PASS: unchanged logical truth values; identical paired initialization; true vs straight-through gradients')


if __name__=='__main__':
    main()
