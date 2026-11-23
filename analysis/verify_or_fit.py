"""Verify saved fitted models using the original literal-form gate equations."""
import hashlib
import json
from pathlib import Path
import torch
from experiments.or_semantics_fit import SemanticOR


def main():
    torch.set_num_threads(1)
    d=torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    root=Path('runs/or_semantics_extended')
    reports=[]
    for source in sorted(root.glob('*/step_050000.pt')):
        saved=torch.load(source,weights_only=False)
        m=SemanticOR(saved['config']['gradient'],saved['config']['seed'])
        m.load_state_dict(saved['model'])
        record=dict(checkpoint=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),step=saved['step'])
        with torch.no_grad():
            for split in ['train','heldout']:
                e=m.embedding(d['X_'+split]).sigmoid().flatten(1)
                h=(1-(1-e)@m.w.clamp(min=0)-e@(-m.w).clamp(min=0)).clamp(0,1)
                truth=(h@m.v.clamp(min=0)+(1-h)@(-m.v).clamp(min=0)).clamp(0,1)
                implemented=m(d['X_'+split])
                torch.testing.assert_close(truth,implemented,atol=2e-5,rtol=2e-5)
                errors=(truth.argmax(1)!=d['y_'+split]).sum().item()
                assert torch.equal(truth.argmax(1),implemented.argmax(1))
                record[split]=dict(examples=len(truth),errors=errors,
                    truth_min=truth.min().item(),truth_max=truth.max().item(),
                    max_equation_difference=(truth-implemented).abs().max().item())
        assert record['train']['errors']==0
        reports.append(record)
    result=dict(checkpoints=reports,scope='Original signed weighted AND/OR equations, no free biases or constant predicate; zero training classification errors. Held-out errors are reported separately. Floating-point equivalence, not a rational certificate.')
    (root/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
