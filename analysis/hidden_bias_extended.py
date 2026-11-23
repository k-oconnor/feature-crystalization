"""Monitor continued hidden-bias trials without confusing a crossing with retention."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('runs/hidden_bias_extended')
    plan=json.loads((root/'plan.json').read_text())
    records=[]
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    groups=[('tied','relu'),('free','relu'),('free','clipped')]
    for c in plan['configs']:
        path=Path(c['out'])/'metrics.jsonl'
        if not path.exists():
            continue
        rows=[]
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if not rows:
            continue
        first={split:next((r['step'] for r in rows if r[split+'_errors']==0),None) for split in ['train','heldout']}
        joint=[r['train_errors']==0 and r['heldout_errors']==0 for r in rows]
        tail=len(rows)
        while tail>0 and joint[tail-1]:
            tail-=1
        since=rows[tail]['step'] if tail<len(rows) else None
        record=dict(name=path.parent.name,config=c,complete=(path.parent/'summary.json').exists(),
            latest=rows[-1],first_perfect=first,joint_perfect_since=since,
            joint_perfect_trailing_updates=rows[-1]['step']-since if since is not None else 0,
            heldout_imperfect_checks_after_first=sum(r['heldout_errors']>0 for r in rows if first['heldout'] is not None and r['step']>first['heldout']))
        records.append(record)
        col=groups.index((c['bias_mode'],c['activation']))
        for row,split in enumerate(['train','heldout']):
            axes[row,col].plot([r['step'] for r in rows],[100*r[split+'_accuracy'] for r in rows],label=f"seed {c['seed']}")
    for col,(bias,act) in enumerate(groups):
        axes[0,col].set_title(f'{bias} hidden bias / {act}')
        for row in range(2):
            axes[row,col].axvline(10000,color='#888888',ls=':',lw=1)
            axes[row,col].set_ylim(-2,102)
            axes[row,col].grid(alpha=.2)
            if axes[row,col].get_legend_handles_labels()[0]:
                axes[row,col].legend(fontsize=8)
    axes[0,0].set_ylabel('Training accuracy (%)')
    axes[1,0].set_ylabel('Held-out accuracy (%)')
    fig.supxlabel('Total optimizer updates')
    fig.suptitle('Continuation toward 100,000 updates: saved optimizer state, unchanged lr=0.003\nDotted line: original 10k endpoint; shared bounded embeddings and free linear heads')
    fig.tight_layout(rect=(0,.02,1,.94))
    fig.savefig(root/'curves.png',dpi=170)
    fig.savefig(root/'curves.pdf')
    report=dict(planned=len(plan['configs']),completed=sum(r['complete'] for r in records),runs=records,
        scope='Perfect means all recorded train/held-out examples correct. Persistence is measured at monitoring checkpoints, not every intervening update. One split, three seeds per arm; logical hidden layer with free linear head.')
    (root/'report.json').write_text(json.dumps(report,indent=2))
    for r in records:
        print(r['name'],r['latest']['step'],round(r['latest']['train_accuracy'],4),round(r['latest']['heldout_accuracy'],4),r['first_perfect'],r['joint_perfect_trailing_updates'])


if __name__=='__main__':
    main()
