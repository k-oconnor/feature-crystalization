"""Exact rational arbitrary-row-length decision certificate for learned CA models.

This certificate covers binary inputs and thresholded feedback. It does not
certify unthresholded continuous-feedback dynamics or floating-point rounding.
"""
import argparse,hashlib,itertools,json
from pathlib import Path
import torch
from models.learned_universal_ca import LearnedUniversalCA
from analysis.symbolic_distillation import Q,exact_tree,encoder_bounds,decoder_bounds,json_tree


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',default='logic',choices=['logic','mlp']);p.add_argument('--width',type=int,default=8)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--step',type=int,default=100000);a=p.parse_args()
    root=Path('runs/learn_all_rules')/f'{a.kind}_w{a.width}';path=root/f'step_{a.step:06d}.pt'
    ck=torch.load(path,weights_only=True);m=LearnedUniversalCA(a.kind,a.width)
    w={k:exact_tree(v[a.seed].tolist()) for k,v in zip(m.state_dict(),ck['params'])}
    enc={bit:encoder_bounds(a.kind,w,bit) for bit in [0,1]}
    checks=0;failures=[];margin=None
    for rule in range(256):
        program=[Q((rule>>i)&1) for i in range(8)]
        for left,center,right in itertools.product([None,0,1],[0,1],[None,0,1]):
            l=(Q(0),Q(0)) if left is None else enc[left]
            r=(Q(0),Q(0)) if right is None else enc[right]
            low,high=decoder_bounds(a.kind,w,[l[0],Q(center),r[0]]+program,[l[1],Q(center),r[1]]+program)
            target=(rule>>(4*(left or 0)+2*center+(right or 0)))&1
            signed=low if target else -high
            if signed<=0:failures.append(dict(rule=rule,left=left,center=center,right=right,lower=str(low),upper=str(high)))
            margin=signed if margin is None else min(margin,signed);checks+=1
    report=dict(kind=a.kind,width=a.width,seed=a.seed,step=a.step,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        certified=not failures,cases=checks,encoder_intervals={str(k):list(v) for k,v in enc.items()},
        minimum_signed_margin=margin,unresolved_count=len(failures),unresolved_examples=failures[:8],
        scope='All256 rules; arbitrary finite binary row lengths; zero boundaries; repeated evolution with thresholded binary feedback. Exact stored weights interpreted in real arithmetic, not a floating-point or proof-assistant guarantee. Does not certify raw continuous feedback.',
        argument='Encoder outputs remain in [0,1]. Bound its output for each binary cell over every prior state in [0,1]. Check all256 rule programs and all18 boundary/interior neighborhood cases over these intervals. Strict decoder decision margins establish the local rule for every sequence history; binary thresholding closes the update under repetition.')
    result=json_tree(report);dest=root/f'certificate_seed{a.seed}_step{a.step}.json';dest.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
