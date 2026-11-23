"""Summarize the paired hidden-bias/activation experiment and redundant control."""
import json
from pathlib import Path
import statistics
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.activation_comparison import ACTIVATIONS


def main():
    torch.set_num_threads(1)
    root=Path('runs/hidden_bias_factorial')
    plan=json.loads((root/'plan.json').read_text())
    trials=[]
    for c in plan['configs']:
        p=Path(c['out'])/'metrics.jsonl'
        if not p.exists():
            continue
        rows=[]
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if not rows:
            continue
        first={split:next((dict(step=r['step'],cpu_seconds=r['training_cpu_seconds']) for r in rows if r[split+'_errors']==0),None) for split in ['train','heldout']}
        trials.append(dict(config=c,complete=(Path(c['out'])/'summary.json').exists(),first_perfect=first,final=rows[-1],rows=rows))
    groups=[]
    for lr in [.003,.03]:
        for act in ACTIVATIONS:
            for bias in ['tied','free']:
                ts=[t for t in trials if t['complete'] and (t['config']['lr'],t['config']['activation'],t['config']['bias_mode'])==(lr,act,bias)]
                if not ts:
                    continue
                fitted=[t for t in ts if t['first_perfect']['train']]
                groups.append(dict(lr=lr,activation=act,bias=bias,n=len(ts),ever_fit=len(fitted),
                    final_perfect_train=sum(t['final']['train_errors']==0 for t in ts),
                    train_median=statistics.median(t['final']['train_accuracy'] for t in ts),
                    heldout_median=statistics.median(t['final']['heldout_accuracy'] for t in ts),
                    fit_step_median=statistics.median(t['first_perfect']['train']['step'] for t in fitted) if fitted else None))
    identities=[]
    for lr in [.003,.03]:
        for seed in [2,3,4]:
            a=root/f'tied_relu_lr{lr:g}_s{seed}'/'step_010000.pt'
            b=root/f'tied_clipped_lr{lr:g}_s{seed}'/'step_010000.pt'
            if not all((p.parent/'summary.json').exists() for p in [a,b]):
                continue
            wa,wb=[torch.load(p,weights_only=False)['model'] for p in [a,b]]
            identities.append(dict(lr=lr,seed=seed,bitwise_equal=all(torch.equal(v,wb[k]) for k,v in wa.items()),
                                   max_weight_difference=max((v-wb[k]).abs().max().item() for k,v in wa.items())))
    paired=[]
    for lr in [.003,.03]:
        for act in ACTIVATIONS:
            for seed in [2,3,4]:
                ts={t['config']['bias_mode']:t for t in trials if t['complete'] and
                    (t['config']['lr'],t['config']['activation'],t['config']['seed'])==(lr,act,seed)}
                if len(ts)==2:
                    paired.append(dict(lr=lr,activation=act,seed=seed,
                        heldout_tied_minus_free=ts['tied']['final']['heldout_accuracy']-ts['free']['final']['heldout_accuracy'],
                        train_tied_minus_free=ts['tied']['final']['train_accuracy']-ts['free']['final']['train_accuracy']))
    report=dict(completed=sum(t['complete'] for t in trials),planned=len(plan['configs']),groups=groups,
                tied_relu_clipped_final_checks=identities,
                paired_differences=paired,
                trials=[{k:v for k,v in t.items() if k!='rows'} for t in trials],
                scope='Three paired initialization seeds on one split. Free hidden biases add 128 parameters and are decayed by AdamW. All embeddings bounded; linear output head free in all arms.')
    (root/'report.json').write_text(json.dumps(report,indent=2))
    fig,axes=plt.subplots(3,2,figsize=(13,11),sharex=True,sharey=True)
    colors={'tied':'#2563eb','free':'#e66c24'}
    for i,act in enumerate(ACTIVATIONS):
        for j,lr in enumerate([.003,.03]):
            ax=axes[i,j]
            for t in trials:
                c=t['config']
                if (c['activation'],c['lr'])!=(act,lr):
                    continue
                rows=t['rows'];color=colors[c['bias_mode']]
                ax.plot([r['step'] for r in rows],[100*r['train_accuracy'] for r in rows],color=color,ls=':',alpha=.4,lw=1)
                ax.plot([r['step'] for r in rows],[100*r['heldout_accuracy'] for r in rows],color=color,alpha=.8,label=c['bias_mode'] if c['seed']==2 else None)
            ax.set_title(f'{act} | lr {lr:g}')
            ax.set_ylim(-2,102)
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
    fig.suptitle(f'Hidden bias tie x activation: {report["completed"]}/{report["planned"]} runs complete\nShared bounded embeddings; free linear heads; solid=held-out, dotted=train; one line per seed')
    fig.supxlabel('Optimizer updates')
    fig.supylabel('Accuracy (%)')
    fig.tight_layout(rect=(0,.02,1,.94))
    fig.savefig(root/'curves.png',dpi=170)
    fig.savefig(root/'curves.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for col,lr in enumerate([.003,.03]):
        for t in trials:
            c=t['config']
            if not t['complete'] or c['lr']!=lr:
                continue
            x=ACTIVATIONS.index(c['activation'])+(-.15 if c['bias_mode']=='tied' else .15)+(c['seed']-3)*.035
            color=colors[c['bias_mode']]
            axes[0,col].scatter(x,100*t['final']['heldout_accuracy'],color=color,s=45)
            fit=t['first_perfect']['train']
            axes[1,col].scatter(x,fit['step'] if fit else t['final']['step'],color=color,s=45,marker='o' if fit else 'x')
        for row in range(2):
            axes[row,col].set_xticks(range(3),ACTIVATIONS)
            axes[row,col].grid(alpha=.2)
        axes[0,col].set_ylim(-2,102)
        axes[0,col].set_title(f'Learning rate {lr:g}')
        axes[1,col].set_yscale('log')
        axes[1,col].set_ylim(300,15000)
    axes[0,0].set_ylabel('Final held-out accuracy (%)')
    axes[1,0].set_ylabel('Updates to first perfect training fit')
    fig.suptitle('Blue/left: tied hidden bias; orange/right: free hidden bias\nEach dot is a paired seed; crosses denote no perfect fit within budget')
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(root/'comparison.png',dpi=170)
    fig.savefig(root/'comparison.pdf')
    print(json.dumps({k:report[k] for k in ['completed','planned','groups','tied_relu_clipped_final_checks']},indent=2))


if __name__=='__main__':
    main()
