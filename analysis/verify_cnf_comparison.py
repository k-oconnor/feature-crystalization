"""Check CNF checkpoints using independent literal-form OR/AND equations."""
import hashlib
import copy
import json
from pathlib import Path
import torch
from experiments.cnf_comparison import NormalFormModel


def main():
    torch.set_num_threads(1)
    d=torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    roots=[Path('runs/cnf_comparison'),Path('runs/cnf_replication')]
    records=[]
    for root in roots:
        for path in sorted(root.glob('*/step_050000.pt')):
            if not (path.parent/'summary.json').exists():
                continue
            c=torch.load(path,weights_only=False)
            dual=c['config']['polarity']=='complement'
            m=NormalFormModel('cnf',dual,c['config']['seed'])
            m.load_state_dict(c['model'])
            reference=copy.deepcopy(m).double()
            record=dict(checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=c['config']['seed'],polarity=c['config']['polarity'])
            with torch.no_grad():
                for split in ['train','heldout']:
                    x=reference.embedding(d['X_'+split]).sigmoid().flatten(1)
                    h=(x@reference.w.clamp(min=0)+(1-x)@(-reference.w).clamp(min=0)).clamp(0,1)
                    p=(1-(1-h)@reference.v.clamp(min=0)-h@(-reference.v).clamp(min=0)).clamp(0,1)
                    if dual:
                        p=1-p
                    actual=m(d['X_'+split])
                    actual64=reference(d['X_'+split])
                    torch.testing.assert_close(p,actual64,atol=1e-10,rtol=1e-10)
                    record[split]=dict(examples=len(p),float32_errors=(actual.argmax(1)!=d['y_'+split]).sum().item(),
                        literal_float64_errors=(p.argmax(1)!=d['y_'+split]).sum().item(),
                        max_float64_equation_difference=(p-actual64).abs().max().item(),
                        max_float32_reference_difference=(p-actual.double()).abs().max().item(),
                        float32_prediction_disagreements=(p.argmax(1)!=actual.argmax(1)).sum().item(),
                        min_truth=p.min().item(),max_truth=p.max().item())
            records.append(record)
    report=dict(checkpoints=records,scope='Independent float64 literal-form CNF verification, including explicit output negation only for De Morgan controls. Float64 affine/literal expressions are compared tightly; float32 deviations and prediction disagreements are reported explicitly. Not an exact symbolic certificate.')
    (roots[0]/'verification.json').write_text(json.dumps(report,indent=2))
    print('Verified',len(records),'completed checkpoints')


if __name__=='__main__':
    main()
