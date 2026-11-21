"""Train the paper's sequence task with the logic-gate architecture replacement.

No cropped windows: the main one-step task uses all 256 length-8 sequences.
Both bit accuracy and exact-sequence accuracy are reported. Long monitoring
sets are evaluated during training; they are NOT an untouched final test set.
"""
import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from models.sequence_rule30 import SequenceLogic, all_sequences, rule30_step


@torch.no_grad()
def evaluate(model,x,batch_size=128):
    correct_bits=correct_sequences=0
    squared_error=0.
    for batch in x.split(batch_size):
        target=rule30_step(batch)
        output=model(batch)
        correct=(output>=.5)==target.bool()
        correct_bits+=correct.sum().item()
        correct_sequences+=correct.all(1).sum().item()
        squared_error+=(output-target).square().sum().item()
    return dict(bit_accuracy=correct_bits/x.numel(),sequence_accuracy=correct_sequences/len(x),
                mse=squared_error/x.numel(),sequences=len(x),bits=x.numel())


def train(c):
    torch.set_num_threads(2)
    torch.manual_seed(c['seed'])
    out=Path(c['out'])
    if (out/'config.json').exists(): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(c,indent=2))
    x=all_sequences(8)
    y=rule30_step(x)
    test_rng=torch.Generator().manual_seed(c.get('test_seed',24680))
    xtest=torch.randint(0,2,(c['ntest'],1000),generator=test_rng).float()
    sample_rng=torch.Generator().manual_seed(56789)
    probes={8:x[torch.randperm(256,generator=sample_rng)[:16]],
            100:torch.randint(0,2,(2,100),generator=sample_rng).float(),1000:xtest[:1]}
    torch.save(dict(train=x,target=y,test1000=xtest,probes=probes),out/'data.pt')
    model=SequenceLogic(encoder_scale=c.get('encoder_scale'),decoder_scale=c.get('decoder_scale'),
                        head_mass=c.get('head_mass',1.))
    optimizer=torch.optim.Adam(model.parameters(),lr=c['lr'])
    start=time.time()
    history=[]

    def record(epoch,full=False):
        row=dict(epoch=epoch,optimizer_steps=epoch*2,train=evaluate(model,x))
        # Fresh random length-100 monitoring examples, as in the released code.
        xtest100=torch.randint(0,2,(c['ntest'],100),generator=test_rng).float()
        row['test100']=evaluate(model,xtest100)
        if full: row['test1000']=evaluate(model,xtest)
        row['seconds']=time.time()-start
        history.append(row)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        if full or epoch==0 or epoch%c.get('checkpoint_every',c['full_eval_every'])==0:
            snapshot_probes=probes if full else {length:probe for length,probe in probes.items() if length<=100}
            torch.save(dict(epoch=epoch,optimizer_steps=epoch*2,model=model.state_dict(),
                            optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),test_rng=test_rng.get_state(),
                            representations={length:model.snapshot(probe) for length,probe in snapshot_probes.items()}),
                       out/f'checkpoint_epoch_{epoch:06d}.pt')
        print(json.dumps(dict(run=out.name,**row)),flush=True)

    record(0,True)
    for epoch in range(1,c['epochs']+1):
        for ids in torch.randperm(256).split(128):
            optimizer.zero_grad()
            loss=(model(x[ids])-y[ids]).square().mean()
            if c.get('l1',0): loss=loss+c['l1']*sum(p.abs().sum() for p in model.parameters())
            if c.get('l2',0): loss=loss+c['l2']*sum(p.square().sum() for p in model.parameters())
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
            loss.backward()
            optimizer.step()
        full=epoch%c['full_eval_every']==0 or epoch==c['epochs']
        if epoch%c['eval_every']==0 or full: record(epoch,full)
    result=dict(config=c,parameters=sum(p.numel() for p in model.parameters()),final=history[-1],
                best_bit_accuracy_1000=max(r['test1000']['bit_accuracy'] for r in history if 'test1000' in r))
    (out/'result.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='configs/sequence_rule30.json')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--out')
    args=ap.parse_args()
    config=json.loads(Path(args.config).read_text())
    if args.out: config['out']=args.out
    if args.smoke:
        config.update(epochs=10,ntest=16,eval_every=5,full_eval_every=10,
                      out=args.out or 'runs/sequence_rule30_smoke')
    train(config)
