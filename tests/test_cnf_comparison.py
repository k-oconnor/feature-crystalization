import torch
from experiments.cnf_comparison import NormalFormModel,cnf_objective
from experiments.or_semantics_fit import SemanticOR,objective


def main():
    torch.set_num_threads(1)
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    y=x.sum(1)%53
    dnf=NormalFormModel('dnf')
    prior=SemanticOR()
    native=NormalFormModel('cnf')
    for name,w in dnf.state_dict().items():
        assert torch.equal(w,prior.state_dict()[name]) and torch.equal(w,native.state_dict()[name])
    with torch.no_grad():
        torch.testing.assert_close(dnf(x),prior(x),atol=0,rtol=0)
        e=native.embedding(x).sigmoid().flatten(1)
        h=(e@native.w.clamp(min=0)+(1-e)@(-native.w).clamp(min=0)).clamp(0,1)
        p=(1-(1-h)@native.v.clamp(min=0)-h@(-native.v).clamp(min=0)).clamp(0,1)
        torch.testing.assert_close(native(x),p,atol=2e-6,rtol=1e-5)
    # Check De Morgan equivalence both inside and outside saturation boundaries.
    for scale in [1.,4.]:
        a=NormalFormModel('dnf').double()
        b=NormalFormModel('cnf',dual=True).double()
        with torch.no_grad():
            for m in [a,b]:
                m.w.mul_(scale);m.v.mul_(scale)
        pa,za,ha,qa=a.stages(x)
        pb,zb,hb,qb=b.stages(x)
        torch.testing.assert_close(pa,pb,atol=1e-12,rtol=1e-12)
        for loss in ['temperature_ce','temperature_ce_guard']:
            la=objective(pa,qa,y,loss)
            lb=cnf_objective(pb,qb,y,loss)
            torch.testing.assert_close(la,lb,atol=1e-12,rtol=1e-12)
            ga=torch.autograd.grad(la,tuple(a.parameters()),retain_graph=True)
            gb=torch.autograd.grad(lb,tuple(b.parameters()),retain_graph=True)
            for (name,_),u,v in zip(a.named_parameters(),ga,gb):
                torch.testing.assert_close(u,-v if name=='w' else v,atol=1e-10,rtol=1e-9)
    print('PASS: native CNF literal semantics; identical native initialization; exact archived DNF forward; float64 De Morgan forward/loss/mapped-gradient equivalence including saturation')


if __name__=='__main__':
    main()
