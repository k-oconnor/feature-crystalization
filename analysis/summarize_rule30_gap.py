"""Summarize the gap screen and validate final models on new long sequences."""
import json
from pathlib import Path
import torch
from torch.func import functional_call,vmap
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import rule30_step

ROOT=Path('runs/rule30_gap')

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    paths=sorted(ROOT.glob('*/summary.json'))
    if len(paths)!=8:raise RuntimeError(f'Expected8 completed groups, have{len(paths)}')
    # Generated only after the screen is completed; never used for checkpoint selection.
    fresh=torch.randint(0,2,(64,1000),generator=torch.Generator().manual_seed(921184)).float();target=rule30_step(fresh)
    result=[]
    for path in paths:
        summary=json.loads(path.read_text());plan=summary['plan'];ck=torch.load(path.parent/'latest.pt',weights_only=True)
        m=make(**plan['configs'][0]);keys=list(m.state_dict());params=dict(zip(keys,ck['params']))
        errors=torch.zeros(8,dtype=torch.long)
        for batch,truth in zip(fresh.split(8),target.split(8)):
            p=vmap(lambda z:functional_call(m,z,(batch,)))(params)
            errors+=((p>=.5)!=truth.bool()).sum((1,2))
        history=[json.loads(line) for line in (path.parent/'metrics.jsonl').read_text().splitlines()]
        for i,cfg in enumerate(plan['configs']):
            first_train=next((r['step'] for r in history if r['trials'][i]['train_errors']==0),None)
            first_all=next((r['step'] for r in history if all(r['trials'][i][k]==0 for k in ['train_errors','heldout_errors','long_errors'])),None)
            result.append(dict(group=path.parent.name,parameters=plan['parameters'],ntrain=plan['batch_size'],seed=i,kind=cfg['kind'],
                               first_sampled_train_perfect=first_train,first_sampled_all_perfect=first_all,
                               sustained_gap=i in summary['qualified'],final=summary['final'][i],fresh_long_errors=int(errors[i]),fresh_long_bits=64000))
        print(path.parent.name,'fresh errors',errors.tolist(),flush=True)
    report=dict(trials=result,steps=5000,eval_every=250,data_splits=1,
                validation='New fixed64x1000 sequences, seed921184, evaluated only at final checkpoints. Shared across models; not64 independent datasets.',
                limitation='250-update resolution cannot exclude shorter transient gaps. One split per training size, shared init seeds across sizes; these64 runs are not independent dataset replications.')
    (ROOT/'results.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for ax,path in zip(axs.flat,paths):
        rows=[json.loads(line) for line in (path.parent/'metrics.jsonl').read_text().splitlines()]
        n=json.loads(path.read_text())['plan']['batch_size']
        for key,total,color,label in [('train_errors',n*8,'#087f5b','Train'),('heldout_errors',(256-n)*8,'#cc5b2a','Unseen length8'),('long_errors',6400,'#466ca5','Length100')]:
            values=torch.tensor([[t[key]/total for t in r['trials']] for r in rows]).numpy()
            ax.plot([r['step'] for r in rows],values.mean(1),color=color,label=label)
            ax.fill_between([r['step'] for r in rows],values.min(1),values.max(1),color=color,alpha=.12)
        ax.set(title=path.parent.name.replace('_',' '),xlabel='Optimizer update',ylabel='Bit error fraction',xlim=(0,1500),ylim=(-.01,.6))
    axs[0,0].legend(fontsize=8)
    fig.suptitle('Rule30 gap screen: mean and min–max across8 seeds; first1,500 of5,000 updates')
    fig.savefig(ROOT/'gap_screen.png',dpi=170);fig.savefig(ROOT/'gap_screen.pdf');plt.close(fig)

if __name__=='__main__':main()
