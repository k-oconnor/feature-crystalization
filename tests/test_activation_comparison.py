import torch
from experiments.activation_comparison import ActivationMLP, ACTIVATIONS


def main():
    torch.set_num_threads(1)
    d=torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    models=[ActivationMLP(a) for a in ACTIVATIONS]
    source=torch.load('runs/mlp_grokking_control/grokking/step_000000.pt',weights_only=False)
    for m in models:
        assert sum(p.numel() for p in m.parameters())==46517
        for name,value in m.state_dict().items():
            assert torch.equal(value,source['model'][name])
    torch.testing.assert_close(models[1](d['X_train']),models[2](d['X_train']),atol=0,rtol=0)
    for m in models:
        m.calibrate(d['X_train'])
        z=m.stages(d['X_train'])[1]
        torch.testing.assert_close(z.mean(0),torch.zeros(128),atol=1e-6,rtol=0)
        torch.testing.assert_close(z.std(0,unbiased=False),torch.full((128,),.5),atol=1e-6,rtol=0)
        for name,value in m.state_dict().items():
            assert torch.equal(value,models[0].state_dict()[name])
    # Forward-equal saturated models must have different backward behavior.
    for m in models[1:]:
        with torch.no_grad():
            m.fc1.weight.zero_()
            m.fc1.bias.fill_(2.)
        m(d['X_train'][:16]).sum().backward()
    assert models[1].fc1.weight.grad.abs().sum()==0
    assert models[2].fc1.weight.grad.abs().sum()>0
    print('PASS: paired tensors, upstream initialization, label-free calibration, clipped forward equality and gradient contrast')


if __name__=='__main__':
    main()
