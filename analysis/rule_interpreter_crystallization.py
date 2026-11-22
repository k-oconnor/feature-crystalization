"""Replay every early update; certify onset; compare learned clauses with WSP."""
import itertools,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.func import functional_call,vmap
from models.learned_universal_ca import LearnedUniversalCA
from models.sequence_rule30 import all_sequences
from models.universal_ca import encode_rules
from analysis.symbolic_distillation import Q,exact_tree,encoder_bounds,decoder_bounds

ROOT=Path('runs/learn_all_rules/logic_w8')
OUT=Path('runs/rule_interpreter_crystallization')
CASES=[(rule,l,c,r) for rule in range(256) for l,c,r in itertools.product([None,0,1],[0,1],[None,0,1])]
EXPECTED=np.array([(rule>>(4*(l or 0)+2*c+(r or 0)))&1 for rule,l,c,r in CASES])
PROGRAM=np.array([[(rule>>i)&1 for i in range(8)] for rule,l,c,r in CASES],dtype=float)


def exact_margin(w,enc,index):
    rule,l,c,r=CASES[index];left=(Q(0),Q(0)) if l is None else enc[l];right=(Q(0),Q(0)) if r is None else enc[r]
    bits=[Q((rule>>i)&1) for i in range(8)]
    low,high=decoder_bounds('logic',w,[left[0],Q(c),right[0]]+bits,[left[1],Q(c),right[1]]+bits)
    return low if EXPECTED[index] else -high


def probe(state,need_certificate):
    w={k:exact_tree(v.tolist()) for k,v in state.items()};enc={b:encoder_bounds('logic',w,b) for b in [0,1]}
    lo=np.zeros((len(CASES),11));hi=lo.copy();lo[:,3:]=hi[:,3:]=PROGRAM
    for j,(_,l,c,r) in enumerate(CASES):
        lo[j,1]=hi[j,1]=c
        for axis,b in [(0,l),(2,r)]:
            if b is not None:lo[j,axis]=float(enc[b][0]);hi[j,axis]=float(enc[b][1])
    cw=state['decoder.clause_weights'].numpy().astype(float);hw=state['decoder.head_weights'].numpy().astype(float)
    pos=np.maximum(cw,0);neg=np.maximum(-cw,0)
    low=np.clip(1-(1-lo)@pos-hi@neg,0,1);high=np.clip(1-(1-hi)@pos-lo@neg,0,1)
    outlo=np.clip(low@np.maximum(hw,0)+(1-high)@np.maximum(-hw,0),0,1)[:,0]
    outhi=np.clip(high@np.maximum(hw,0)+(1-low)@np.maximum(-hw,0),0,1)[:,0]
    margins=np.where(EXPECTED,outlo-.5,.5-outhi);worst=int(margins.argmin())
    row=dict(bound_min_margin=float(margins[worst]),unresolved_bounds=int((margins<=0).sum()),
        encoder_intervals=[[str(x) for x in enc[b]] for b in [0,1]],
        encoder_exact=enc[0]==(Q(0),Q(0)) and enc[1]==(Q(1),Q(1)))
    if need_certificate:
        margin=exact_margin(w,enc,worst)
        if margin<=0:
            row.update(certified=False,failing_case=list(CASES[worst]),exact_signed_bound=str(margin))
        else:
            exact=[exact_margin(w,enc,i) for i in range(len(CASES))]
            row.update(certified=min(exact)>0,exact_min_margin=str(min(exact)))
    return row


def final_clauses():
    ck=torch.load(ROOT/'step_100000.pt',weights_only=True);m=LearnedUniversalCA()
    m.load_state_dict(dict(zip(m.state_dict(),[v[1] for v in ck['params']])))
    patterns=all_sequences(3);x=torch.cat([patterns.repeat(256,1),encode_rules(torch.arange(256)).repeat_interleave(8,0)],1)
    with torch.no_grad():h=m.decoder.representations(x);contribution=h*m.decoder.head_weights[:,0]
    cw=exact_tree(m.decoder.clause_weights.tolist());hw=exact_tree(m.decoder.head_weights.tolist());rows=[]
    for j in range(8):
        pattern=int(contribution[:,j].reshape(256,8).mean(0).argmax());on=[];off=[]
        for rule in range(256):
            for neighborhood in range(8):
                values=[Q((neighborhood>>shift)&1) for shift in [2,1,0]]+[Q((rule>>i)&1) for i in range(8)]
                activation=max(Q(0),min(Q(1),Q(1)-sum((1-v)*cw[i][j] if cw[i][j]>=0 else v*(-cw[i][j]) for i,v in enumerate(values))))
                value=activation*hw[j][0]
                (on if neighborhood==pattern and (rule>>pattern)&1 else off).append(value)
        assert min(on)>Q(1,2) and max(off)<Q(1,2)
        rows.append(dict(clause=j,pattern=f'{pattern:03b}',rule_bit=pattern,
            on_contribution_min=str(min(on)),on_contribution_max=str(max(on)),off_contribution_max=str(max(off)),
            on_min_float=float(min(on)),on_max_float=float(max(on)),off_max_float=float(max(off)),
            head_weight=float(m.decoder.head_weights[j,0].detach()),exact_boolean_predicate_verified=True))
    assert sorted(r['rule_bit'] for r in rows)==list(range(8))
    return rows


def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    template=LearnedUniversalCA();keys=list(template.state_dict());ck=torch.load(ROOT/'step_000000.pt',weights_only=True)
    ps=nn.ParameterList([nn.Parameter(p.clone()) for p in ck['params']]);opt=torch.optim.Adam(ps,lr=.003);opt.load_state_dict(ck['optimizer'])
    g=torch.Generator();g.set_state(ck['rng']);d=torch.load(ROOT/'data.pt',weights_only=True)['train']
    def forward(x,b):return vmap(lambda p:functional_call(template,dict(zip(keys,p)),(x,b)))(tuple(ps))
    rows=[];trajectory=[];first=None;encoder_first=None;checks=[]
    for step in range(3001):
        if step:
            ids=torch.randint(len(d['x']),(128,),generator=g);opt.zero_grad()
            loss=(forward(d['x'][ids],d['bits'][ids])-d['y'][ids]).square().mean((1,2)).sum();loss.backward();opt.step()
        state={k:p[1].detach().clone() for k,p in zip(keys,ps)}
        row=dict(step=step,**probe(state,first is None));rows.append(row)
        trajectory.append(torch.cat([v.flatten() for v in state.values()]))
        if row['encoder_exact'] and encoder_first is None:encoder_first=step
        if row.get('certified') and first is None:
            first=step;torch.save(dict(step=step,model=state,optimizer=opt.state_dict(),params=[p.detach().clone() for p in ps],rng=g.get_state()),OUT/'first_certified.pt')
            torch.save(dict(step=step-1,model=previous),OUT/'before_certificate.pt')
            print('FIRST EXACT CERTIFICATE',step,flush=True)
        previous=state
        if step%1000==0:
            ref=torch.load(ROOT/f'step_{step:06d}.pt',weights_only=True)
            equal=all(torch.equal(p.detach(),q) for p,q in zip(ps,ref['params']))
            checks.append(dict(step=step,bitwise_equal=equal));assert equal,'Replay mismatch'
            print('replay',step,'exact match; margin',row['bound_min_margin'],flush=True)
    (OUT/'trajectory.json').write_text(json.dumps(rows))
    torch.save(dict(steps=torch.arange(3001),weights=torch.stack(trajectory),keys=keys,shapes=[list(v.shape) for v in previous.values()]),OUT/'trajectory.pt')
    report=dict(seed=1,first_encoder_identity=encoder_first,first_exact_decision_certificate=first,replay_checks=checks,
        clauses_at_100k=final_clauses(),source_sha256=hashlib.sha256((ROOT/'step_100000.pt').read_bytes()).hexdigest(),
        scope='Every update0..3000 replayed. Before first passing certificate, each update has at least one exact nonpositive interval-bound witness. Certificate is for binary inputs and thresholded feedback in real arithmetic. Clause predicates threshold each weighted contribution at0.5; this does not say activations are binary or that each clause alone supplies the whole output.')
    (OUT/'analysis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
