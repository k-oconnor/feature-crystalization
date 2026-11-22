"""Long-operand validation and exact inductive carry-state certificates."""
import argparse,itertools,json,hashlib
from pathlib import Path
import torch
from models.serial_addition import SerialAdder,targets
from analysis.symbolic_distillation import exact_tree,logic_block,affine,sigmoid_bounds,Q,json_tree

ROOT=Path('runs/serial_addition')

def cell_bounds(kind,w,a,b,interval):
    lo=[Q(a),Q(b),interval[0]];hi=[Q(a),Q(b),interval[1]]
    if kind=='logic':
        # CA-transfer cells append eight constant-one rule inputs.
        if len(w['cell.clause_weights'])==11:
            lo += [Q(1)]*8;hi += [Q(1)]*8
        l,h=logic_block(lo,hi,w['cell.clause_weights'],w['cell.head_weights'])
        return (l[0]-Q(1,2),h[0]-Q(1,2)),(l[1],h[1])
    l,h=affine(lo,hi,w['cell.hidden.weight'],w['cell.hidden.bias'])
    l,h=affine([max(Q(0),x) for x in l],[max(Q(0),x) for x in h],w['cell.output.weight'],w['cell.output.bias'])
    return (l[0],h[0]),sigmoid_bounds(l[1],h[1])

def certify(m,ranges):
    w={k:exact_tree(v.tolist()) for k,v in m.state_dict().items()}
    # Candidate intervals come from observations; every transition is then
    # checked for all states in those intervals using rational arithmetic.
    for pad in [0.00001,.0001,.001,.005,.01,.03,.05,.1,.2]:
        intervals={c:(Q(max(0,int((ranges[c][0]-pad)*1e6)),10**6),Q(min(10**6,int((ranges[c][1]+pad)*1e6)+1),10**6)) for c in [0,1]}
        cases=[];ok=True
        for c,a,b in itertools.product([0,1],[0,1],[0,1]):
            margin,nxt=cell_bounds(m.kind,w,a,b,intervals[c]);total=a+b+c
            good=margin[0]>0 if total%2 else margin[1]<0
            dest=intervals[total//2]
            if not(good and dest[0]<=nxt[0] and nxt[1]<=dest[1]):ok=False;break
            cases.append(dict(carry=c,a=a,b=b,decision_bounds=margin,next_state_bounds=nxt))
        if not ok:continue
        initial=[]
        for a,b in itertools.product([0,1],repeat=2):
            margin,nxt=cell_bounds(m.kind,w,a,b,(Q(0),Q(0)));total=a+b;dest=intervals[total//2]
            good=margin[0]>0 if total%2 else margin[1]<0
            if not(good and dest[0]<=nxt[0] and nxt[1]<=dest[1]):ok=False;break
            initial.append(dict(a=a,b=b,decision_bounds=margin,next_state_bounds=nxt))
        if ok:return dict(certified=True,intervals=intervals,initial=initial,transitions=cases,
                          scope='Exact stored weights in real arithmetic. Initial state0, arbitrary finite binary operand lengths, one zero-input overflow step. Inductive two-state invariant; not a floating-point execution proof.')
    return dict(certified=False,reason='No inductive interval pair verified; this is inconclusive, not an impossibility result.')

@torch.no_grad()
def main(validation_seed=921268):
    torch.set_num_threads(1);paths=sorted(ROOT.glob('*/summary.json'))
    if len(paths)!=6:raise RuntimeError(f'Expected6 completed groups, have{len(paths)}')
    g=torch.Generator().manual_seed(validation_seed);sets={}
    for n,count in [(64,256),(256,64)]:sets[f'random{n}']=torch.nn.functional.pad(torch.randint(0,2,(count,n,2),generator=g).float(),(0,0,0,1))
    chains=[]
    for n in [8,16,64,256]:
        x=torch.zeros(4,n+1,2);x[0,:n,0]=1;x[0,0,1]=1;x[1]=x[0].flip(-1);x[2,:n]=1
        x[3,0]=1;x[3,1:n,0]=torch.arange(n-1)%2;x[3,1:n,1]=1-x[3,1:n,0]
        sets[f'carry{n}']=x
    results=[];certificates=[]
    for path in paths:
        summary=json.loads(path.read_text());plan=summary['plan'];ck=torch.load(path.parent/'latest.pt',weights_only=True)
        m=SerialAdder(plan['kind'],plan['width']);keys=list(m.state_dict())
        for i,row in enumerate(summary['final']):
            m.load_state_dict({k:p[i] for k,p in zip(keys,ck['params'])});r=dict(group=path.parent.name,seed=i,parameters=plan['parameters'],step=summary['step'],validation_seed=validation_seed,final=row)
            if row['train_errors']!=0:results.append(r);continue
            validation={};states=[];carries=[]
            for name,x in sets.items():
                y,c=targets(x);p,h=m(x,return_states=True);bad=(p>=.5)!=y.bool()
                validation[name]=dict(bit_errors=int(bad.sum()),sequence_errors=int(bad.any(1).sum()),bits=y.numel())
                states.append(h[:,1:,0].flatten());carries.append(c[:,1:].flatten())
            h=torch.cat(states);c=torch.cat(carries);ranges=[[float(h[c==v].min()),float(h[c==v].max())] for v in [0,1]]
            proof=certify(m,ranges);r.update(validation=validation,carry_state_ranges=ranges,certified=proof['certified'])
            if proof['certified']:
                checkpoint=ROOT/f'certified_{path.parent.name}_seed{i}_step{summary["step"]}.pt'
                torch.save(dict(model=m.state_dict(),kind=plan['kind'],width=plan['width'],seed=i,step=summary['step']),checkpoint)
                certificates.append(dict(group=path.parent.name,seed=i,step=summary['step'],checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),**proof))
            results.append(r);print(path.parent.name,i,'errors',sum(z['bit_errors'] for z in validation.values()),'certified',proof['certified'],'ranges',ranges,flush=True)
    (ROOT/'results.json').write_text(json.dumps(results,indent=2));(ROOT/'certificates.json').write_text(json.dumps(json_tree(certificates),indent=2,default=str))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validation-seed',type=int,default=921268);main(p.parse_args().validation_seed)
