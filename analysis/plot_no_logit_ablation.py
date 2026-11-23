"""Compare output-transform controls on matched learning rates."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('runs/no_logit_ablation')
    fig,axes=plt.subplots(3,3,figsize=(14,10),sharex=True)
    conditions=[('logic','logit / true gradient','#777777','--'),
                ('logic_ste','logit / straight-through','#9467bd','--'),
                ('logic_no_logit','no logit / true gradient','#2563eb','-'),
                ('logic_ste_no_logit','no logit / straight-through','#e66c24','-')]
    for col,lr in enumerate([.0003,.003,.03]):
        for variant,label,color,style in conditions:
            source=root if 'no_logit' in variant else Path('runs/gate_constraint_ablation')
            p=source/f'{variant}_lr{lr:g}'/'metrics.jsonl'
            if not p.exists():
                continue
            rows=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
            for row,key in enumerate(['train_accuracy','heldout_accuracy','train_loss']):
                factor=100 if row<2 else 1
                axes[row,col].plot([r['step'] for r in rows],[factor*r[key] for r in rows],label=label,color=color,ls=style)
        axes[0,col].set_title(f'AdamW lr {lr:g}; wd 0.03')
        for row in range(3):
            axes[row,col].grid(alpha=.2)
            axes[row,col].set_xlim(0,10000)
            if row<2:
                axes[row,col].set_ylim(-2,102)
    for row,label in enumerate(['Train accuracy (%)','Held-out accuracy (%)','Train cross-entropy']):
        axes[row,0].set_ylabel(label)
    axes[0,0].legend(fontsize=7)
    fig.supxlabel('Optimizer updates')
    fig.suptitle('Retain logical output clamp; remove only logit conversion\nSame initialization and split; incomplete curves stop at latest recorded update')
    fig.tight_layout(rect=(0,.02,1,.96))
    fig.savefig(root/'curves.png',dpi=170)
    fig.savefig(root/'curves.pdf')


if __name__=='__main__':
    main()
