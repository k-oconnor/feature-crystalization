"""Transfer a learned ReLU solution to identical-width clipped/STE neurons.

For finite input domain D and M > max_{x in D,j} ReLU(z_j(x)), replace
W_hidden,b_hidden by W_hidden/M,b_hidden/M and W_out by M*W_out.
Then clip(z/M,0,1)=ReLU(z)/M, so all logits are preserved in real arithmetic.
This is a constructed capacity witness, not a clipped-network training run.
"""
import hashlib
import json
from pathlib import Path
import torch
from experiments.activation_comparison import ActivationMLP


def main():
    torch.set_num_threads(1)
    root=Path('runs/activation_comparison')
    source=root/'native_relu_lr0.03_s2/step_010000.pt'
    c=torch.load(source,weights_only=False)
    relu=ActivationMLP('relu')
    relu.load_state_dict(c['model'])
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    y=x.sum(1)%53
    with torch.no_grad():
        logits,z,h=relu.stages(x)
        scale=max(1.,h.max().item())*1.01
        clipped=ActivationMLP('clipped')
        clipped.load_state_dict(relu.state_dict())
        clipped.fc1.weight.div_(scale)
        clipped.fc1.bias.div_(scale)
        clipped.readout.weight.mul_(scale)
        ste=ActivationMLP('ste_clipped')
        ste.load_state_dict(clipped.state_dict())
        scores=clipped(x)
        torch.testing.assert_close(scores,logits,atol=2e-4,rtol=2e-5)
        torch.testing.assert_close(scores,ste(x),atol=0,rtol=0)
        assert (scores.argmax(1)==y).all() and (logits.argmax(1)==y).all()
        report=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            pairs=len(x),parameters=sum(p.numel() for p in clipped.parameters()),scale=scale,
            max_absolute_logit_difference=(scores-logits).abs().max().item(),
            relu_parameter_norm=sum(p.square().sum().item() for p in relu.parameters())**.5,
            clipped_parameter_norm=sum(p.square().sum().item() for p in clipped.parameters())**.5,
            relu_errors=(logits.argmax(1)!=y).sum().item(),clipped_errors=(scores.argmax(1)!=y).sum().item(),
            ste_errors=(ste(x).argmax(1)!=y).sum().item(),
            claim='Constructed same-width capacity witness on all 2809 modulo-53 inputs. Forward equivalence follows algebraically in real arithmetic; stored float32 model is exhaustively checked. This is not learned clipped generalization.')
    torch.save(dict(model=clipped.state_dict(),report=report),root/'clipped_capacity_witness.pt')
    (root/'clipped_capacity_witness.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
