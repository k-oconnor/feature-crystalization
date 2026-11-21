"""Measure weight movement across the original 99,992-parameter transition."""
import json
from pathlib import Path
import torch
import numpy as np

ROOT=Path('runs/sequence_transition_seed0')
OUT=Path('runs/rule30_weight_space')


def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    def load(step):
        paths=list(ROOT.glob(f'*/step_{step:06d}.pt'))
        return torch.load(paths[0],weights_only=True)['model']
    steps=[0,100,200,300,400,490,498,499,500,501,502,600,700,800]
    states={s:load(s) for s in steps}
    initial=states[0];rows=[]
    for step in steps:
        s=states[step]
        rows.append(dict(step=step,weight_norm=float(torch.cat([v.flatten() for v in s.values()]).norm()),
                         displacement_from_init=float(torch.cat([(s[k]-initial[k]).flatten() for k in s]).norm())))
    transitions=[]
    for a,b in [(498,499),(499,500),(500,501),(501,502)]:
        blocks=[]
        for name in states[a]:
            old,new=states[a][name],states[b][name];d=new-old
            blocks.append(dict(name=name,parameters=old.numel(),l2=float(d.norm()),
                               relative_l2=float(d.norm()/old.norm()),max_abs=float(d.abs().max()),
                               sign_flips=int(((old>=0)!=(new>=0)).sum())))
        old=torch.cat([v.flatten() for v in states[a].values()]);new=torch.cat([v.flatten() for v in states[b].values()])
        transitions.append(dict(before=a,after=b,l2=float((new-old).norm()),relative_l2=float((new-old).norm()/old.norm()),blocks=blocks))
    report=dict(parameters=sum(v.numel() for v in initial.values()),trajectory=rows,transitions=transitions,
                source=str(ROOT),scope='Original fixed successful seed; raw Euclidean parameter coordinates. Correctness metrics come from stored million-bit evaluations.')
    (OUT/'original_large_model.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(transitions,indent=2))


if __name__=='__main__':main()
