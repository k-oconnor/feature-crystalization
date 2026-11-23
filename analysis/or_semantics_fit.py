"""Compare fitting and saturation for unchanged logical OR forward semantics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.or_semantics_fit import LOSSES


def main(root_path='runs/or_semantics_fit'):
    root=Path(root_path)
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
        if rows:
            first=next((r['step'] for r in rows if r['train_errors']==0),None)
            tail=len(rows)
            while tail>0 and rows[tail-1]['train_errors']==0:
                tail-=1
            trials.append(dict(config=c,complete=(p.parent/'summary.json').exists(),final=rows[-1],
                best_train=max(r['train_accuracy'] for r in rows),
                first_train_perfect=first,
                perfect_train_since=rows[tail]['step'] if tail<len(rows) else None,
                imperfect_checks_after_first=sum(r['train_errors']>0 for r in rows if first is not None and r['step']>first),rows=rows))
    report=dict(completed=sum(t['complete'] for t in trials),planned=len(plan['configs']),
                trials=[{k:v for k,v in t.items() if k!='rows'} for t in trials],
                scope='One seed, one split, 10k-update fitting screen. All forward outputs remain signed weighted OR truth values. Losses have different units; compare accuracy and saturation.')
    (root/'report.json').write_text(json.dumps(report,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(14,8),sharey=True)
    labels=['CE','CE / T=.1','Balanced MSE','CE / T=.1 + guard']
    for i,init in enumerate(['standard','class_prior']):
        for j,grad in enumerate(['true','ste']):
            ax=axes[i,j]
            for k,lr in enumerate([.00003,.0003]):
                ts=[next((t for t in trials if (t['config']['initialization'],t['config']['gradient'],t['config']['lr'],t['config']['loss'])==(init,grad,lr,loss)),None) for loss in LOSSES]
                xs=[n+(-.18 if k==0 else .18) for n in range(4)]
                vals=[100*t['final']['train_accuracy'] if t else 0 for t in ts]
                color=['#2563eb','#e66c24'][k]
                ax.bar(xs,vals,width=.32,color=color,alpha=.75,label=f'train lr={lr:g}')
                ax.scatter(xs,[100*t['final']['heldout_accuracy'] if t else 0 for t in ts],color=color,marker='D',s=25,label=f'heldout lr={lr:g}')
            ax.set_xticks(range(4),labels,rotation=12)
            ax.set_title(f'{init} init | {grad} gradients')
            ax.set_ylim(0,105)
            ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'Keep AND/OR semantics: {report["completed"]}/{report["planned"]} trials complete\nBars: latest training accuracy; diamonds: latest held-out accuracy')
    fig.supylabel('Accuracy (%)')
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(root/'comparison.png',dpi=170)
    fig.savefig(root/'comparison.pdf')
    plt.close(fig)
    best=sorted(trials,key=lambda t:t['final']['train_accuracy'],reverse=True)[:4]
    nrows=max(1,(len(best)+1)//2)
    fig,axes=plt.subplots(nrows,2,figsize=(13,4*nrows),sharex=True,sharey=True,squeeze=False)
    for ax,t in zip(axes.flat,best):
        c=t['config'];rows=t['rows']
        for split,color in [('train','#2563eb'),('heldout','#e66c24')]:
            ax.plot([r['step'] for r in rows],[100*r[split+'_accuracy'] for r in rows],color=color,label=split)
        ax.set_title(f"{c['initialization']} / {c['gradient']} / {c['loss']}\nlr={c['lr']:g}",fontsize=10)
        ax.set_ylim(-2,102)
        ax.grid(alpha=.2)
        ax.legend()
    for ax in list(axes.flat)[len(best):]:
        ax.set_visible(False)
    fig.suptitle(f'{len(best)} strongest fits by latest training accuracy (exploratory selection)')
    fig.supxlabel('Optimizer updates')
    fig.supylabel('Accuracy (%)')
    fig.tight_layout(rect=(0,.02,1,.94))
    fig.savefig(root/'fit_curves.png',dpi=170)
    fig.savefig(root/'fit_curves.pdf')
    print('Completed',report['completed'],'of',report['planned'])
    for t in sorted(trials,key=lambda t:t['final']['train_accuracy'],reverse=True)[:8]:
        print(Path(t['config']['out']).name,t['final']['step'],round(t['final']['train_accuracy'],4),round(t['final']['heldout_accuracy'],4),'saturation',round(t['final']['output_saturation'],3))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='runs/or_semantics_fit')
    main(p.parse_args().root)
