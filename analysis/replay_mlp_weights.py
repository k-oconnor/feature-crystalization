"""Replay the selected 16-parameter MLP with per-update weights and certificates."""
import itertools
import json
from pathlib import Path
import torch
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences, rule30_step
from analysis.symbolic_distillation import exact_tree, encoder_bounds, decoder_bounds, Q

ROOT=Path('runs/rule30_weight_space')

def main():
    torch.set_num_threads(1)
    m=make('mlp',1,1,2,6,'default')
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    g=torch.Generator().manual_seed(7191)
    x=all_sequences(8);y=rule30_step(x)
    weights=[];rows=[]
    @torch.no_grad()
    def record(step):
        weights.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
        w={k:exact_tree(v.tolist()) for k,v in m.state_dict().items()}
        enc={b:encoder_bounds('mlp',w,b) for b in (0,1)}
        margins=[]
        for l,c,r in itertools.product([None,0,1],[0,1],[None,0,1]):
            a=(Q(0),Q(0)) if l is None else enc[l]
            b=(Q(0),Q(0)) if r is None else enc[r]
            lo,hi=decoder_bounds('mlp',w,[a[0],Q(c),b[0]],[a[1],Q(c),b[1]])
            target=int(bool(l)^(bool(c) or bool(r)))
            margins.append(float(lo if target else -hi))
        p=m(x)
        rows.append(dict(step=step,train_errors=int(((p>=.5)!=y.bool()).sum()),
                         certified_logit_margin=min(margins),encoder_ranges=[[float(v) for v in enc[b]] for b in (0,1)]))
    record(0)
    for base in range(0,2000,2):
        for offset,ids in enumerate(torch.randperm(256,generator=g).split(128),1):
            opt.zero_grad();loss=(m(x[ids])-y[ids]).square().mean();loss.backward();opt.step()
            record(base+offset)
        if (base+2)%500==0:print('MLP replay',base+2,flush=True)
    weights=torch.stack(weights)
    reference=torch.load('runs/minimal_sequence/certified_mlp.pt',weights_only=True)
    ref=torch.cat([v.flatten() for v in reference['model'].values()])
    deviation=float((weights[1250]-ref).abs().max())
    result=dict(rows=rows,seed=6,init='default',lr=.003,shuffle_seed=7191,
                reference_max_abs_difference=deviation,
                first_train_perfect=next(r['step'] for r in rows if r['train_errors']==0),
                first_certified=next(r['step'] for r in rows if r['certified_logit_margin']>0))
    torch.save(dict(weights=weights,keys=list(m.state_dict()),shapes=[v.shape for v in m.state_dict().values()]),ROOT/'mlp_trajectory.pt')
    (ROOT/'mlp_analysis.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='rows'})

if __name__=='__main__':main()
