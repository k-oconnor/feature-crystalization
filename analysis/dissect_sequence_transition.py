"""Causal, fixed-checkpoint interventions; never changes training weights on disk."""
import json
from pathlib import Path
import torch
from experiments.sequence_transition import ROOT, SOURCE, make_model, measure
from models.sequence_rule30 import rule30_step

def load(step):
    candidates=list(ROOT.glob(f'*/step_{step:06d}.pt'))
    m=make_model()
    m.load_state_dict(torch.load(candidates[0],weights_only=True)['model'])
    return m

def stats(p,y):
    return dict(errors=int(((p>=.5)!=y.bool()).sum()),bits=y.numel(),
                min_margin=float(((2*y-1)*(p-.5)).min()))

@torch.no_grad()
def truncated(m,x,k):
    b,t=x.shape
    states=[]
    positions=torch.arange(t)
    for direction in [-1,1]:
        h=x.new_zeros(b,t,m.state)
        for distance in range(k,0,-1):
            ix=positions+direction*distance
            valid=(ix>=0)&(ix<t)
            bits=x[:,ix.clamp(0,t-1)]
            new=m.encoder(torch.cat([bits[...,None],h],-1).reshape(-1,m.state+1)).reshape_as(h)
            h=torch.where(valid[None,:,None],new,h)
        states.append(h)
    f=torch.cat([states[0],x[...,None],states[1]],-1).reshape(-1,2*m.state+1)
    return torch.cat([m.decoder(z) for z in f.split(4096)]).reshape_as(x)

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    summary=json.loads((ROOT/'summary.json').read_text())
    after=summary['first_perfect_fixed_long_step']; before=after-1
    g=torch.Generator().manual_seed(314159)
    x=torch.randint(0,2,(128,100),generator=g).float(); y=rule30_step(x)
    # Balanced counterfactuals: fix only the central neighborhood, randomize everything else.
    cf=torch.randint(0,2,(8*256,33),generator=g).float()
    triples=torch.tensor([[int(c) for c in f'{i:03b}'] for i in range(8)]).float()
    cf[:,15:18]=triples.repeat_interleave(256,0)
    result=dict(before=before,after=after,diagnostic_seed=314159,checkpoints={},swaps=[])
    pre,post=load(before),load(after)
    result['parameter_changes']={}
    for name,a in pre.state_dict().items():
        b=post.state_dict()[name]
        result['parameter_changes'][name]=dict(l2_change=float((b-a).norm()),
            relative_l2_change=float((b-a).norm()/a.norm()),max_change=float((b-a).abs().max()),
            sign_flips=int(((a>=0)!=(b>=0)).sum()))
    fa,fb=pre.features(x),post.features(x)
    result['representation_change']=dict(mean_absolute=float((fb-fa).abs().mean()),max_absolute=float((fb-fa).abs().max()))
    for step in sorted(set([400,before,after,600,800])):
        m=load(step); p=m(x)
        row=dict(baseline=stats(p,y),truncation={})
        for k in [1,2,4,8]:
            q=truncated(m,x,k)
            row['truncation'][k]=dict(**stats(q,y),max_prediction_change=float((q-p).abs().max()))
        f=m.features(cf)[:,16,:]; h=m.decoder.representations(f)
        q=m.decoder(f); target=rule30_step(cf)[:,16]
        row['counterfactual']=dict(**stats(q,target),patterns=[dict(pattern=f'{i:03b}',
            min=float(q[i*256:(i+1)*256].min()),max=float(q[i*256:(i+1)*256].max()),
            mean=float(q[i*256:(i+1)*256].mean())) for i in range(8)])
        # Head contributions are nonnegative signed-literal masses before the OR clamp.
        w=m.decoder.head_weights[:,0]
        contributions=torch.where(w[None,:]>=0,h,1-h)*w.abs()[None,:]
        ranking=contributions.mean(0).argsort(descending=True)
        row['head']=dict(nonzero=int((w.abs()>1e-8).sum()),positive=int((w>0).sum()),
            negative=int((w<0).sum()),ablation={})
        for n in [1,10,50,100,500]:
            ablated=(contributions.sum(1)-contributions[:,ranking[:n]].sum(1)).clamp(0,1)
            row['head']['ablation'][n]=stats(ablated,target)
        row['head']['top_clauses']=[dict(index=int(i),weight=float(w[i]),
            mean_activation_by_pattern=h[:,i].reshape(8,256).mean(1).tolist()) for i in ranking[:10]]
        result['checkpoints'][step]=row
        print('dissected',step,flush=True)
    for e in [before,after]:
        for d in [before,after]:
            m=load(e); m.decoder.load_state_dict(load(d).decoder.state_dict())
            result['swaps'].append(dict(encoder_step=e,decoder_step=d,**stats(m(x),y)))
    # Larger separation makes the encoder/readout contribution more identifiable.
    for e,d in [(400,800),(800,400)]:
        m=load(e);m.decoder.load_state_dict(load(d).decoder.state_dict())
        result['swaps'].append(dict(encoder_step=e,decoder_step=d,**stats(m(x),y)))
    result['local_circuit_enumeration']={}
    for step in [before,after,800]:
        m=load(step); cases=[]
        for left in [None,0,1]:
            for center in [0,1]:
                for right in [None,0,1]:
                    states=[]
                    for bit in [left,right]:
                        z=torch.zeros(1,m.state)
                        states.append(z if bit is None else m.encoder(torch.cat([torch.tensor([[float(bit)]]),z],1)))
                    f=torch.cat([states[0],torch.tensor([[float(center)]]),states[1]],1)
                    p=float(m.decoder(f));target=(left or 0)^(center|(right or 0))
                    cases.append(dict(left=left,center=center,right=right,prediction=p,target=target,correct=(p>=.5)==bool(target)))
        result['local_circuit_enumeration'][step]=cases
    data=torch.load(SOURCE/'data.pt',weights_only=True)
    result['million_bit_swaps']=[]
    for e,d in [(before,after),(after,before)]:
        m=load(e);m.decoder.load_state_dict(load(d).decoder.state_dict())
        result['million_bit_swaps'].append(dict(encoder_step=e,decoder_step=d,metrics=measure(m,data['test1000'])))
    (ROOT/'mechanism.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()
