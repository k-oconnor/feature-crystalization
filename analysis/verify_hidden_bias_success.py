"""Exhaustively verify first-perfect checkpoints on the entire modulo-53 domain."""
import hashlib
import json
from pathlib import Path
import torch
from experiments.hidden_bias_factorial import HiddenBiasMLP


def main():
    torch.set_num_threads(1)
    root=Path('runs/hidden_bias_extended')
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    records=[]
    for p in sorted(root.glob('tied_*/first_heldout_1.0.pt')):
        c=torch.load(p,weights_only=False)
        m=HiddenBiasMLP(c['config']['activation'],c['config']['bias_mode'],c['config']['seed'])
        m.load_state_dict(c['model'])
        with torch.no_grad():
            errors=(m(x).argmax(1)!=x.sum(1)%53).sum().item()
        assert errors==0,(p,errors)
        records.append(dict(checkpoint=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                            seed=c['config']['seed'],step=c['step'],exhaustive_pairs=len(x),errors=errors))
    report=dict(verified=records,scope='Logical AND hidden layer with free linear head; exhaustive finite-domain check, not a fully logical OR-output model.')
    (root/'first_success_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
