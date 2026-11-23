import torch
from experiments.or_semantics_fit import SemanticOR,objective,LOSSES


def main():
    torch.set_num_threads(1)
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    true,ste=SemanticOR('true'),SemanticOR('ste')
    assert sum(p.numel() for p in true.parameters())==46336
    with torch.no_grad():
        for scale in [1.,10.,100.]:
            m=SemanticOR('true')
            m.v.mul_(scale)
            e=m.embedding(x).sigmoid().flatten(1)
            h=(1-(1-e)@m.w.clamp(min=0)-e@(-m.w).clamp(min=0)).clamp(0,1)
            expected=(h@m.v.clamp(min=0)+(1-h)@(-m.v).clamp(min=0)).clamp(0,1)
            torch.testing.assert_close(m(x),expected,atol=2e-6,rtol=1e-5)
            ste.load_state_dict(m.state_dict())
            torch.testing.assert_close(m(x),ste(x),atol=0,rtol=0)
        w=true.w.clone();e=true.embedding.weight.clone()
        true.calibrate_head(x)
        assert torch.equal(w,true.w) and torch.equal(e,true.embedding.weight)
        torch.testing.assert_close(true(x).mean(0),torch.full((53,),1/53),atol=1e-7,rtol=1e-5)
        p,z,h,q=true.stages(x)
        before=p.clone()
        for loss in LOSSES:
            assert torch.isfinite(objective(p,q,x.sum(1)%53,loss))
        assert torch.equal(before,true(x))
    q=torch.tensor([[2.,2.]],requires_grad=True)
    objective(q.clamp(0,1),q,torch.tensor([0]),'temperature_ce').backward()
    assert q.grad.abs().sum()==0
    q.grad=None
    objective(q.clamp(0,1),q,torch.tensor([0]),'temperature_ce_guard').backward()
    assert (q.grad>0).all()
    print('PASS: exact signed AND/OR forward semantics; STE forward equality; class-prior initialization; unchanged outputs under all losses; guard supplies oversaturation recovery gradient')


if __name__=='__main__':
    main()
