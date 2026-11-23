"""Check whether unclipping a completed model recovers useful class rankings."""
import json
from pathlib import Path
import torch
from experiments.gate_constraint_ablation import Ablation


def main():
    torch.set_num_threads(1)
    d=torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    root=Path('runs/no_logit_ablation')
    report={}
    for p in sorted(root.glob('*/step_010000.pt')):
        c=torch.load(p,weights_only=False)
        m=Ablation(c['config']['variant'])
        m.load_state_dict(c['model'])
        item={}
        with torch.no_grad():
            for split in ['train','heldout']:
                scores,z,h,q=m.stages(d['X_'+split])
                y=d['y_'+split]
                tie=(scores==scores.max(1,keepdim=True).values).sum(1)
                item[split]=dict(clipped_accuracy=(scores.argmax(1)==y).float().mean().item(),
                    preclamp_accuracy=(q.argmax(1)==y).float().mean().item(),
                    top_tie_fraction=(tie>1).float().mean().item(),
                    mean_top_tie_count=tie.float().mean().item(),
                    head_min=q.min().item(),head_max=q.max().item())
        report[p.parent.name]=item
    (root/'ranking_diagnostic.json').write_text(json.dumps(report,indent=2))
    print(f'Analyzed {len(report)} completed runs')


if __name__=='__main__':
    main()
