"""Matched data/optimizer baseline with coarse and automatic fine checkpoint replay."""
import argparse,json,time
from pathlib import Path
import torch
from models.sequence_mlp import SequenceMLP
from experiments.sequence_transition import SOURCE,measure


def run(out,steps,lr,seed):
    torch.set_num_threads(2)
    out=Path(out)
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    data=torch.load(SOURCE/'data.pt',weights_only=True)
    torch.manual_seed(seed)
    model=SequenceMLP()
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    config=dict(seed=seed,lr=lr,steps=steps,parameters=sum(p.numel() for p in model.parameters()),
        source_data=str(SOURCE/'data.pt'),architecture='Shared bidirectional 33->64->32 ReLU/sigmoid MLP encoder; 65->1429->1 ReLU/sigmoid MLP decoder',
        loss='MSE',batch_size=128,coarse_interval=100,fine_interval=10,
        initialization='PyTorch Linear default; no weight decay',
        batch_order='Seeded torch.randperm after model initialization; architecture-specific RNG consumption means batches are not paired with the logic run.',
        caveat='Architecture-matched MLP blocks, not a fixed-length feedforward net or the original paper architecture. Monitored test set is not untouched.')
    assert config['parameters']==100000
    (out/'config.json').write_text(json.dumps(config,indent=2))
    x,y=data['train'],data['target'];start=time.time()

    def record(step,stage):
        folder=out/stage;folder.mkdir(exist_ok=True)
        r=dict(step=step,epoch=step/2,train=measure(model,x),test1000=measure(model,data['test1000']),seconds=time.time()-start)
        path=folder/f'step_{step:06d}.pt'
        torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
            representations={k:model.snapshot(v) for k,v in data['probes'].items()}),path)
        with (folder/'metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        print(stage,step,'train errors',r['train']['bit_errors'],'long errors',r['test1000']['bit_errors'],flush=True)
        return r

    def advance(first,last,interval,stage):
        rows=[]
        # Every saved/resumed step is an epoch boundary; RNG restores next shuffle.
        assert first%2==0 and last%2==0
        for step in range(first,last,2):
            for offset,ids in enumerate(torch.randperm(256).split(128),1):
                opt.zero_grad();loss=(model(x[ids])-y[ids]).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError(step)
                loss.backward();opt.step()
                n=step+offset
                if n%interval==0 or n==last:rows.append(record(n,stage))
        return rows

    rows=[record(0,'coarse')]+advance(0,steps,100,'coarse')
    transitions={}
    for key in ['train','test1000']:
        transitions[key]=next((r['step'] for i,r in enumerate(rows) if r[key]['bit_errors']==0 and all(z[key]['bit_errors']==0 for z in rows[i:])),None)
    summary=dict(config=config,coarse_first_sustained_perfect=transitions,final=rows[-1])
    if all(v is not None for v in transitions.values()):
        lo=max(0,min(transitions.values())-100);hi=min(steps,max(transitions.values())+100)
        ck=torch.load(out/'coarse'/f'step_{lo:06d}.pt',weights_only=True)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'])
        fine=[record(lo,'fine')]+advance(lo,hi,10,'fine')
        expected=torch.load(out/'coarse'/f'step_{hi:06d}.pt',weights_only=True)
        assert all(torch.equal(v,expected['model'][k]) for k,v in model.state_dict().items())
        summary['fine_replay_exact_match']=True
        summary['fine_first_sustained_perfect']={key:next((r['step'] for i,r in enumerate(fine) if r[key]['bit_errors']==0 and all(z[key]['bit_errors']==0 for z in fine[i:])),None) for key in ['train','test1000']}
    # Fresh confirmation of the final coarse checkpoint, independent of monitoring.
    model.load_state_dict(torch.load(out/'coarse'/f'step_{steps:06d}.pt',weights_only=True)['model'])
    fresh=torch.randint(0,2,(1000,1000),generator=torch.Generator().manual_seed(8675309)).float()
    summary['fresh_final']=measure(model,fresh)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/sequence_mlp_seed0');p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--lr',type=float,default=.0001);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();run(a.out,a.steps,a.lr,a.seed)
