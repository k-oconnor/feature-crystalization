"""Summarize paired activation trials; preserve missing/censored fit times."""
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.activation_comparison import ACTIVATIONS

COLORS=dict(relu='#2563eb',clipped='#e66c24',ste_clipped='#009d77')


def main():
    root=Path('runs/activation_comparison')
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
                pass  # A concurrently written final line is excluded until complete.
        if not rows:
            continue
        first={}
        for split in ['train','heldout']:
            first[split]=next((dict(step=r['step'],training_wall_seconds=r['training_wall_seconds'],training_cpu_seconds=r['training_cpu_seconds']) for r in rows if r[split+'_errors']==0),None)
        final=rows[-1]
        trials.append(dict(config=c,complete=(Path(c['out'])/'summary.json').exists(),first_perfect=first,
                           final=final,rows=rows))
    groups=[]
    for init in ['native','calibrated']:
        for lr in [.003,.03]:
            for act in ACTIVATIONS:
                runs=[t for t in trials if t['config']['init']==init and t['config']['lr']==lr and t['config']['activation']==act]
                complete=[t for t in runs if t['complete']]
                fitted=[t for t in complete if t['first_perfect']['train'] is not None]
                if not complete:
                    continue
                item=dict(init=init,lr=lr,activation=act,completed=len(complete),ever_fit=len(fitted),
                          final_perfect_train=sum(t['final']['train_errors']==0 for t in complete),
                          final_perfect_heldout=sum(t['final']['heldout_errors']==0 for t in complete),
                          final_train_median=statistics.median(t['final']['train_accuracy'] for t in complete),
                          final_heldout_median=statistics.median(t['final']['heldout_accuracy'] for t in complete),
                          fit_step_median_among_successes=statistics.median(t['first_perfect']['train']['step'] for t in fitted) if fitted else None,
                          fit_cpu_seconds_median_among_successes=statistics.median(t['first_perfect']['train']['training_cpu_seconds'] for t in fitted) if fitted else None)
                groups.append(item)
    report=dict(planned=len(plan['configs']),completed=sum(t['complete'] for t in trials),groups=groups,
                trials=[{k:v for k,v in t.items() if k!='rows'} for t in trials],
                caveat='Three initialization seeds share one split. Timing during concurrent training is not an isolated throughput benchmark; see benchmark.json. Missing fit times mean censored, not success.')
    (root/'report.json').write_text(json.dumps(report,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    for i,init in enumerate(['native','calibrated']):
        for j,lr in enumerate([.003,.03]):
            ax=axes[i,j]
            for act in ACTIVATIONS:
                for t in trials:
                    c=t['config']
                    if (c['init'],c['lr'],c['activation'])!=(init,lr,act):
                        continue
                    rows=t['rows']
                    ax.plot([r['step'] for r in rows],[100*r['train_accuracy'] for r in rows],color=COLORS[act],ls=':',alpha=.35,lw=1)
                    ax.plot([r['step'] for r in rows],[100*r['heldout_accuracy'] for r in rows],color=COLORS[act],alpha=.75,lw=1.3,label=act if c['seed']==2 else None)
            ax.set_title(f'{init} initialization | lr {lr:g}')
            ax.set_ylim(-2,102)
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
    fig.suptitle(f'Activation-only comparison: {report["completed"]}/{report["planned"]} runs complete\nSolid: held-out; dotted: train; each line is one paired seed; all heads linear')
    fig.supxlabel('Optimizer updates')
    fig.supylabel('Accuracy (%)')
    fig.tight_layout(rect=(0,.02,1,.94))
    fig.savefig(root/'curves.png',dpi=170)
    fig.savefig(root/'curves.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    bench=json.loads((root/'benchmark.json').read_text())
    axes[0,0].bar(ACTIVATIONS,[bench['median_ms'][a] for a in ACTIVATIONS],color=[COLORS[a] for a in ACTIVATIONS])
    axes[0,0].set_title('Isolated CPU update cost')
    axes[0,0].set_ylabel('Milliseconds (median of three repeats)')
    for t in trials:
        c=t['config']
        if c['init']!='native' or c['lr']!=.03:
            continue
        rows=t['rows']; steps=[r['step'] for r in rows];color=COLORS[c['activation']]
        axes[0,1].plot(steps,[r['preactivation_rms'] for r in rows],color=color,alpha=.7)
        axes[0,2].plot(steps,[100*r['hidden_high'] for r in rows],color=color,alpha=.7)
        axes[1,0].plot(steps,[sum(v*v for v in r['weight_norms'].values())**.5 for r in rows],color=color,alpha=.7)
        probe=[r for r in rows if 'true_surrogate_gradient_cosine' in r]
        axes[1,1].plot([r['step'] for r in probe],[r['true_surrogate_gradient_cosine'] for r in probe],color=color,alpha=.7,label=c['activation'] if c['seed']==2 else None)
        axes[1,2].plot(steps,[r['hidden_variance'] for r in rows],color=color,alpha=.7)
    for ax,title in zip([axes[0,1],axes[0,2],axes[1,0],axes[1,1],axes[1,2]],
                        ['Preactivation RMS','Preactivations >= 1 (%)','Total parameter L2 norm','True/surrogate gradient cosine','Mean hidden variance across examples']):
        ax.set_title(title)
        ax.set_xlabel('Optimizer updates')
        ax.grid(alpha=.2)
    axes[1,1].legend(fontsize=8)
    fig.suptitle('Neuron dynamics: native initialization, lr 0.03, three paired seeds\nReLU has no upper cap; the >=1 statistic measures clipping only for the other activations')
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(root/'dynamics.png',dpi=170)
    fig.savefig(root/'dynamics.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for col,lr in enumerate([.003,.03]):
        for t in trials:
            c=t['config']
            if c['lr']!=lr or not t['complete']:
                continue
            position=ACTIVATIONS.index(c['activation'])
            position+=(-.14 if c['init']=='native' else .14)+(c['seed']-3)*.035
            fit=t['first_perfect']['train']
            marker=('o' if c['init']=='native' else '^') if fit else 'x'
            for row,key in enumerate(['step','training_cpu_seconds']):
                value=fit[key] if fit else t['final'][key]
                axes[row,col].scatter(position,max(value,1e-6),marker=marker,color=COLORS[c['activation']],s=50)
        for row in range(2):
            axes[row,col].set_xticks(range(3),ACTIVATIONS)
            axes[row,col].set_yscale('log')
            axes[row,col].grid(alpha=.2)
        axes[0,col].set_title(f'Learning rate {lr:g}')
    axes[0,0].set_ylabel('Updates to first perfect training fit')
    axes[1,0].set_ylabel('Training CPU seconds to first perfect fit')
    fig.suptitle('Fitting speed: circles=native, triangles=calibrated, each point=one seed\nCrosses are censored: not fitted by budget. CPU time excludes evaluation and saving.')
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(root/'fit_speed.png',dpi=170)
    fig.savefig(root/'fit_speed.pdf')
    print(json.dumps(dict(completed=report['completed'],planned=report['planned'],groups=groups),indent=2))


if __name__=='__main__':
    main()
