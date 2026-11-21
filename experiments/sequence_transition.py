"""Deterministic coarse/fine/unit-step localization on fixed monitoring data.

Timing is optimizer updates (two per training epoch). 'First perfect' means
zero errors on a finite specified set, never proof over all binary sequences.
"""
import json
import time
from pathlib import Path
import torch
from models.sequence_rule30 import SequenceLogic, rule30_step

ROOT=Path('runs/sequence_transition_seed0')
SOURCE=Path('runs/sequence_rule30_v1/seed0_lr0.0001')
TRACE=Path('runs/sequence_rule30_trace/seed0_lr1e-4')


def make_model():
    c=json.loads((SOURCE/'config.json').read_text())
    return SequenceLogic(encoder_scale=c['encoder_scale'],decoder_scale=c['decoder_scale'],head_mass=c['head_mass'])


@torch.no_grad()
def measure(model,x,batch_size=128,target_fn=rule30_step):
    bit_errors=sequence_errors=0
    loss=0.
    counts=torch.zeros(8,dtype=torch.int64)
    errors=torch.zeros(8,dtype=torch.int64)
    minimum=torch.full((8,),float('inf'))
    maximum=torch.full((8,),-float('inf'))
    sums=torch.zeros(8,dtype=torch.float64)
    smallest_margin=float('inf')
    worst=None
    for start in range(0,len(x),batch_size):
        batch=x[start:start+batch_size]
        target=target_fn(batch)
        p=model(batch)
        bad=(p>=.5)!=target.bool()
        bit_errors+=bad.sum().item()
        sequence_errors+=bad.any(1).sum().item()
        loss+=(p-target).square().sum().item()
        margin=(2*target-1)*(p-.5)
        flat=int(margin.argmin())
        row,col=divmod(flat,x.shape[1])
        if margin[row,col].item()<smallest_margin:
            smallest_margin=margin[row,col].item()
            worst=dict(sequence=start+row,position=col,prediction=p[row,col].item(),target=target[row,col].item(),
                       neighborhood=batch[row,max(0,col-5):col+6].int().tolist())
        left=torch.nn.functional.pad(batch[:,:-1],(1,0)).long()
        right=torch.nn.functional.pad(batch[:,1:],(0,1)).long()
        patterns=4*left+2*batch.long()+right
        for k in range(8):
            mask=patterns==k
            n=mask.sum()
            if n:
                counts[k]+=n
                errors[k]+=bad[mask].sum()
                sums[k]+=p[mask].double().sum()
                minimum[k]=torch.minimum(minimum[k],p[mask].min())
                maximum[k]=torch.maximum(maximum[k],p[mask].max())
    return dict(bit_errors=bit_errors,sequence_errors=sequence_errors,bits=x.numel(),sequences=len(x),
                bit_accuracy=1-bit_errors/x.numel(),sequence_accuracy=1-sequence_errors/len(x),
                mse=loss/x.numel(),min_margin=smallest_margin,worst=worst,
                patterns=[dict(pattern=f'{k:03b}',count=counts[k].item(),errors=errors[k].item(),
                               mean_prediction=(sums[k]/counts[k]).item(),min_prediction=minimum[k].item(),
                               max_prediction=maximum[k].item()) for k in range(8)])


def replay(name, checkpoints, data):
    out=ROOT/name
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    torch.manual_seed(0)
    model=make_model()
    opt=torch.optim.Adam(model.parameters(),lr=.0001)
    train=data['train']
    target=data['target']
    points=set(checkpoints)
    step=0
    rows=[]
    start=time.time()

    def save():
        row=dict(stage=name,step=step,epoch=step/2,
                 train=measure(model,train),test1000=measure(model,data['test1000']))
        reference=TRACE/f'checkpoint_epoch_{step//2:06d}.pt'
        if step%2==0 and reference.exists():
            expected=torch.load(reference,weights_only=True)
            row['exact_reference_match']=all(torch.equal(v,expected['model'][k]) for k,v in model.state_dict().items())
            if not row['exact_reference_match']: raise AssertionError(f'Replay diverged at step {step}')
        row['seconds']=time.time()-start
        torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        representations={length:model.snapshot(probe) for length,probe in data['probes'].items()}),
                   out/f'step_{step:06d}.pt')
        rows.append(row)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        print(name,step,'train errors',row['train']['bit_errors'],'long errors',row['test1000']['bit_errors'],
              'margin',row['test1000']['min_margin'],flush=True)
    if 0 in points: save()
    while step<max(points):
        for ids in torch.randperm(256).split(128):
            opt.zero_grad()
            loss=(model(train[ids])-target[ids]).square().mean()
            loss.backward()
            opt.step()
            step+=1
            if step in points: save()
            if step==max(points): break
    return rows


def first_perfect(rows,key):
    for i,row in enumerate(rows):
        if row[key]['bit_errors']==0 and all(r[key]['bit_errors']==0 for r in rows[i:]):
            return row['step']
    raise RuntimeError(f'No sustained perfect checkpoint for {key}')


if __name__=='__main__':
    torch.set_num_threads(2)
    ROOT.mkdir(parents=True,exist_ok=True)
    data=torch.load(SOURCE/'data.pt',weights_only=True)
    coarse=replay('coarse',range(0,801,100),data)
    hi=first_perfect(coarse,'test1000')
    train_hi=first_perfect(coarse,'train')
    lo=min(hi,train_hi)-100
    fine=replay('fine',range(max(0,lo),max(hi,train_hi)+51,10),data)
    fine_hi=first_perfect(fine,'test1000')
    fine_train=first_perfect(fine,'train')
    unit_lo=max(0,min(fine_hi,fine_train)-10)
    unit_hi=max(fine_hi,fine_train)
    exact=replay('unit',range(unit_lo,unit_hi+3),data)
    perfect=first_perfect(exact,'test1000')
    perfect_train=first_perfect(exact,'train')
    model=make_model()
    model.load_state_dict(torch.load(ROOT/'unit'/f'step_{perfect:06d}.pt',weights_only=True)['model'])
    fresh=torch.randint(0,2,(1000,1000),generator=torch.Generator().manual_seed(8675309)).float()
    summary=dict(seed=0,coarse_interval=100,fine_interval=10,final_interval=1,
                 first_perfect_train_step=perfect_train,first_perfect_fixed_long_step=perfect,
                 observed_delay_steps=perfect-perfect_train,measured_sustained_through_step=800,
                 fresh_million_bit_confirmation=measure(model,fresh),
                 caveat='Finite-set threshold crossing; not a proof over all sequences or all seeds. Coarse/fine/unit evaluations use fixed data.')
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
