"""Clause alignment and one-update interventions around interpreter certification."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path('runs/rule_interpreter_crystallization')
PATTERNS=np.array([[(p>>s)&1 for s in [2,1,0]] for p in range(8)])
PROGRAM=np.array([[(r>>i)&1 for i in range(8)] for r in range(256)])
X=np.concatenate([np.tile(PATTERNS,(256,1)),np.repeat(PROGRAM,8,axis=0)],axis=1)
Y=np.array([(r>>p)&1 for r in range(256) for p in range(8)])


def contributions(cw,hw):
    h=np.clip(1-(1-X)@np.maximum(cw,0)-X@np.maximum(-cw,0),0,1)
    return h*np.maximum(hw,0)+(1-h)*np.maximum(-hw,0)


def measure(cw,hw):
    c=contributions(cw,hw);p=np.clip(c.sum(1),0,1)
    bad=(p>=.5)!=Y;return dict(errors=int(bad.sum()),min_margin=float(np.min((2*Y-1)*(p-.5))))


def main():
    report=json.loads((ROOT/'analysis.json').read_text());trajectory=torch.load(ROOT/'trajectory.pt',weights_only=True)['weights'].numpy().astype(float)
    first=report['first_exact_decision_certificate'];before=trajectory[first-1];after=trajectory[first]
    cw0,hw0=before[3:91].reshape(11,8),before[91:99];cw1,hw1=after[3:91].reshape(11,8),after[91:99]
    hybrid=dict(before=measure(cw0,hw0),after=measure(cw1,hw1),new_clauses_old_heads=measure(cw1,hw0),old_clauses_new_heads=measure(cw0,hw1))
    single=[]
    for i in range(3,99):
        changed=before.copy();changed[i]=after[i]
        reverted=after.copy();reverted[i]=before[i]
        forward=measure(changed[3:91].reshape(11,8),changed[91:99]);back=measure(reverted[3:91].reshape(11,8),reverted[91:99])
        if forward['errors']==0 or back['errors']>0:
            single.append(dict(flat_index=i,parameter='decoder.clause_weights' if i<91 else 'decoder.head_weights',
                coordinate=[(i-3)//8,(i-3)%8] if i<91 else [i-91,0],before=float(before[i]),after=float(after[i]),
                replacing_only_this=forward,reverting_only_this=back))
    mapping=[r['rule_bit'] for r in report['clauses_at_100k']]
    masks=np.stack([np.array([p==pattern and ((rule>>pattern)&1) for rule in range(256) for p in range(8)],bool) for pattern in mapping],1)
    clause_errors=[];on=[];off=[]
    for weights in trajectory:
        c=contributions(weights[3:91].reshape(11,8),weights[91:99]);clause_errors.append(((c>.5)!=masks).sum(0).tolist())
        on.append([float(c[masks[:,i],i].min()) for i in range(8)]);off.append([float(c[~masks[:,i],i].max()) for i in range(8)])
    milestones=[]
    for j,p in enumerate(mapping):
        errors=np.array(clause_errors)[:,j];good=np.flatnonzero(errors==0);bad=np.flatnonzero(errors!=0)
        stable=int(bad[-1]+1) if len(bad) and bad[-1]<3000 else (0 if len(bad)==0 else None)
        milestones.append(dict(clause=j,pattern=f'{p:03b}',first_exact_boolean_match_in_float64=int(good[0]) if len(good) else None,stable_through_3000_from=stable))
    c0=contributions(cw0,hw0);p0=np.clip(c0.sum(1),0,1);c1=contributions(cw1,hw1);p1=np.clip(c1.sum(1),0,1)
    cooperative=np.flatnonzero((Y==1)&(c1.max(1)<=.5)&(c1.sum(1)>.5))
    cooperative_examples=[dict(rule=int(i//8),pattern=f'{i%8:03b}',contributions=c1[i].tolist(),output=float(p1[i])) for i in cooperative[:3]]
    failures=[dict(rule=int(i//8),pattern=f'{i%8:03b}',target=int(Y[i]),before=float(p0[i]),after=float(p1[i]),before_contributions=c0[i].tolist(),after_contributions=c1[i].tolist()) for i in np.flatnonzero((p0>=.5)!=Y)]
    result=dict(hybrids=hybrid,single_weight_interventions=single,last_errors=failures,clause_milestones=milestones,
        cooperative_positive_cases_at_first_certificate=len(cooperative),cooperative_examples=cooperative_examples,
        update_l2=float(np.linalg.norm(after-before)),weight_norm=float(np.linalg.norm(before)),
        scope='Float64 evaluations of stored weights on all2048 binary rule/neighborhood inputs; encoder is already certified identity at both crossing checkpoints. Per-clause threshold is applied to weighted contribution, not raw activation. Final100k clause equivalence has separate exact rational verification.')
    (ROOT/'mechanism.json').write_text(json.dumps(result,indent=2));(ROOT/'clause_trajectory.json').write_text(json.dumps(dict(errors=clause_errors,on_min=on,off_max=off,mapping=mapping)))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
