"""Scientific figure of the paired gate-constraint ablations (live or complete)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.gate_constraint_ablation import VARIANTS


def main():
    root=Path('runs/gate_constraint_ablation')
    fig,axes=plt.subplots(len(VARIANTS),3,figsize=(13,20),sharex=True,sharey=True)
    for i,variant in enumerate(VARIANTS):
        for j,lr in enumerate([.0003,.003,.03]):
            ax=axes[i,j]
            p=root/f'{variant}_lr{lr:g}'/'metrics.jsonl'
            if p.exists():
                rows=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
                for split,color in [('train','#2563eb'),('heldout','#e66c24')]:
                    ax.plot([r['step'] for r in rows],[100*r[split+'_accuracy'] for r in rows],color=color,label=split)
                ax.text(.98,.05,f"latest: {rows[-1]['step']:,}",ha='right',transform=ax.transAxes,fontsize=8)
            else:
                ax.text(.5,.5,'Queued',ha='center',transform=ax.transAxes)
            ax.set_ylim(-2,102)
            ax.set_xlim(0,10000)
            ax.grid(alpha=.2)
            if i==0:
                ax.set_title(f'AdamW lr={lr:g}, wd=0.03')
            if j==0:
                ax.set_ylabel(variant.replace('_',' ')+'\naccuracy (%)')
    axes[0,0].legend()
    fig.supxlabel('Optimizer updates')
    fig.suptitle('Gate constraints on modulo-53 addition | paired seed 2, fixed split\nPartial curves are ongoing runs; absence of fit is not an expressivity proof')
    fig.tight_layout(rect=(0,.02,1,.97))
    fig.savefig(root/'curves.png',dpi=150)
    fig.savefig(root/'curves.pdf')


if __name__=='__main__':
    main()
