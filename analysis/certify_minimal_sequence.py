"""Sound interval bounds for all binary sequences using frozen scalar-state models.

All recurrent states lie in [0,1]. Bound the encoder for each input bit with
the preceding state anywhere in [0,1], then bound each of 18 neighbor/boundary
cases at the decoder. Strict separation from 0.5 certifies classification in
real arithmetic with the stored weights; numerical tests separately check PyTorch.
"""
import json,shutil
from pathlib import Path
import torch
from experiments.search_minimal_sequence import make
from models.sequence_mlp import MLPBlock
from models.sequence_rule30 import all_sequences,rule30_step
from experiments.sequence_transition import measure

ROOT=Path('runs/minimal_sequence')

def affine(lo,hi,w,b):
    pos=w.clamp(min=0);neg=w.clamp(max=0)
    return lo@pos.T+hi@neg.T+b,hi@pos.T+lo@neg.T+b

def bounds(block,lo,hi):
    if isinstance(block,MLPBlock):
        a,b=affine(lo,hi,block.hidden.weight,block.hidden.bias)
        a,b=affine(a.relu(),b.relu(),block.output.weight,block.output.bias)
        return a.sigmoid(),b.sigmoid()
    w=block.clause_weights;pos=w.clamp(min=0);neg=(-w).clamp(min=0)
    a=(1-((1-lo)@pos+hi@neg)).clamp(0,1)
    b=(1-((1-hi)@pos+lo@neg)).clamp(0,1)
    w=block.head_weights;pos=w.clamp(min=0);neg=(-w).clamp(min=0)
    return (a@pos+(1-b)@neg).clamp(0,1),(b@pos+(1-a)@neg).clamp(0,1)

@torch.no_grad()
def certify(m):
    m=m.double();enc={}
    for bit in [0,1]:
        lo=torch.tensor([[bit,0.]],dtype=torch.float64);hi=torch.tensor([[bit,1.]],dtype=torch.float64)
        a,b=bounds(m.encoder,lo,hi);enc[bit]=(float(a),float(b))
    cases=[]
    for left in [None,0,1]:
        for center in [0,1]:
            for right in [None,0,1]:
                l=(0.,0.) if left is None else enc[left]
                r=(0.,0.) if right is None else enc[right]
                lo=torch.tensor([[l[0],center,r[0]]],dtype=torch.float64)
                hi=torch.tensor([[l[1],center,r[1]]],dtype=torch.float64)
                a,b=bounds(m.decoder,lo,hi);target=(left or 0)^(center|(right or 0))
                margin=float(a)-.5 if target else .5-float(b)
                cases.append(dict(left=left,center=center,right=right,target=target,lower=float(a),upper=float(b),margin=margin))
    return dict(certified=all(c['margin']>1e-6 for c in cases),encoder_ranges=enc,cases=cases,
        minimum_certified_margin=min(c['margin'] for c in cases),
        scope='All finite nonempty binary sequences with zero boundaries; real-arithmetic interval argument, with >1e-6 guard; separate float32 checks.')

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    result=[]
    for kind,folder in [('logic','logic_s1_e1_d2_positive'),('mlp','mlp_s1_e1_d2')]:
        chosen=None
        for path in sorted((ROOT/folder).glob('winner_*.pt')):
            ck=torch.load(path,weights_only=True);m=make(**ck['config']);m.load_state_dict(ck['model'])
            certificate=certify(m)
            if certificate['certified']:
                chosen=(path,ck,m.float(),certificate);break
        if chosen is None:raise RuntimeError(f'No certificate found for {kind}')
        path,ck,m,certificate=chosen
        exhaustive=[]
        for length in range(1,13):
            x=all_sequences(length);errors=int(((m(x)>=.5)!=rule30_step(x).bool()).sum())
            assert errors==0;exhaustive.append(dict(length=length,errors=errors,bits=x.numel()))
        # Reserved until this final frozen-model certification, distinct from search sets.
        fresh=torch.randint(0,2,(1000,1000),generator=torch.Generator().manual_seed(20261120)).float()
        validation=measure(m,fresh);assert validation['bit_errors']==0
        saved=ROOT/f'certified_{kind}.pt';shutil.copyfile(path,saved)
        row=dict(kind=kind,source=str(path),checkpoint=str(saved),config=ck['config'],step=ck['step'],
            parameters=sum(p.numel() for p in m.parameters()),certificate=certificate,
            exhaustive=exhaustive,final_reserved_test=validation,
            weights={k:v.tolist() for k,v in ck['model'].items()})
        result.append(row);print(kind,row['parameters'],'CERTIFIED margin',certificate['minimum_certified_margin'],flush=True)
    (ROOT/'certificates.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
