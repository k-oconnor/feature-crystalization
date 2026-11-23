import torch
from experiments.hidden_bias_factorial import HiddenBiasMLP
from experiments.gate_constraint_ablation import Ablation


def main():
    torch.set_num_threads(1)
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    base=HiddenBiasMLP('relu','tied')
    with torch.no_grad():
        for bias in ['tied','free']:
            for act in ['relu','clipped','ste_clipped']:
                m=HiddenBiasMLP(act,bias)
                assert sum(p.numel() for p in m.parameters())==({'tied':46389,'free':46517}[bias])
                for name,v in base.state_dict().items():
                    assert torch.equal(v,m.state_dict()[name])
                torch.testing.assert_close(m(x),base(x),atol=0,rtol=0)
                if act=='relu':
                    prior=Ablation('free_head_bias' if bias=='tied' else 'free_both_biases')
                    torch.testing.assert_close(m(x),prior(x),atol=0,rtol=0)
        # Check constrained forward equivalence over different gate scales.
        for scale in [.006,.02,.2]:
            a=HiddenBiasMLP('relu','tied')
            a.w.uniform_(-scale,scale)
            b=HiddenBiasMLP('clipped','tied')
            b.load_state_dict(a.state_dict())
            assert a.stages(x)[1].max()<=1.000001
            torch.testing.assert_close(a(x),b(x),atol=1e-6,rtol=1e-6)
    # Short paired optimization verifies that the redundant upper clamp agrees.
    a,b=HiddenBiasMLP('relu','tied'),HiddenBiasMLP('clipped','tied')
    oa,ob=[torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.03) for m in [a,b]]
    for _ in range(20):
        for m,opt in [(a,oa),(b,ob)]:
            opt.zero_grad()
            torch.nn.functional.cross_entropy(m(x[:128]),x[:128].sum(1)%53).backward()
            opt.step()
    for name,v in a.state_dict().items():
        torch.testing.assert_close(v,b.state_dict()[name],atol=1e-6,rtol=1e-5)
    print('PASS: six matched initial functions; counts; earlier-control equivalence; tied ReLU/clamp identity and training check')


if __name__=='__main__':
    main()
