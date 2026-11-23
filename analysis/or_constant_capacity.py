"""Construct an OR-semantic readout of an already learned logical-hidden model.

For free scores s=hV+b, N=sum negative magnitudes(V), P=sum positive(V),
choose C>=max(N-b), alpha>0 with alpha*max(C+b+P)<1.
Use OR weights alpha*V plus a constant-true predicate of weight
alpha*(C+b-N). Then OR(h,True)=alpha*(s+C) on all h in [0,1]^128.
This is a capacity witness with one extra constant predicate, NOT training.
"""
import hashlib
import json
from pathlib import Path
import torch
from experiments.hidden_bias_factorial import HiddenBiasMLP


def main():
    torch.set_num_threads(1)
    source=Path('runs/hidden_bias_extended/tied_relu_lr0.003_s3/first_heldout_1.0.pt')
    c=torch.load(source,weights_only=False)
    m=HiddenBiasMLP('relu','tied',3)
    m.load_state_dict(c['model'])
    with torch.no_grad():
        negative=(-m.v).clamp(min=0).sum(0)
        positive=m.v.clamp(min=0).sum(0)
        shift=max(0.,(negative-m.bo).max().item())+1e-5
        scale=1/(1.01*(shift+m.bo+positive).max().item())
        constant_weights=scale*(shift+m.bo-negative)
        v=torch.cat([scale*m.v,constant_weights[None]],dim=0)
        x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
        scores,z,h=m.stages(x)
        assert h.min()>=0 and h.max()<=1
        features=torch.cat([h,torch.ones(len(x),1)],dim=1)
        raw=features@v.clamp(min=0)+(1-features)@(-v).clamp(min=0)
        truth=raw.clamp(0,1)
        expected=scale*(scores+shift)
        torch.testing.assert_close(truth,expected,atol=2e-6,rtol=1e-5)
        errors=(truth.argmax(1)!=x.sum(1)%53).sum().item()
        assert errors==0 and raw.min()>=0 and raw.max()<1
        report=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            shift=shift,scale=scale,pairs=len(x),errors=errors,
            truth_min=truth.min().item(),truth_max=truth.max().item(),
            max_affine_equivalence_error=(truth-expected).abs().max().item(),
            constant_true_weight_min=constant_weights.min().item(),
            dense_parameter_slots=sum(p.numel() for p in m.parameters()),
            scope='Constructed signed-OR readout with one added constant True predicate. Same parameter count as the free-bias head (constant weights replace biases). The fixed common shift/scale is absorbed into weights, not a dynamic normalization. This is not an OR training success or a capacity proof for the original head without True.')
    root=Path('runs/or_semantics_fit')
    root.mkdir(parents=True,exist_ok=True)
    torch.save(dict(embedding=m.embedding.state_dict(),and_weights=m.w.detach(),or_weights=v,
                    constant_true=True,report=report),root/'constant_true_witness.pt')
    (root/'constant_true_witness.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
