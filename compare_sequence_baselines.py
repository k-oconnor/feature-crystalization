"""Scientific comparison figure and machine-readable summary of completed runs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('runs/sequence_mlp_comparison');root.mkdir(exist_ok=True)
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
summary=[]
sources=[('Logic seed 0',Path('runs/sequence_transition_seed0'))]+[(f'MLP seed {s}',Path(f'runs/sequence_mlp_seed{s}')) for s in range(3)]
for label,folder in sources:
    rows={}
    for stage in ['coarse','fine','unit']:
        p=folder/stage/'metrics.jsonl'
        if p.exists():
            for line in p.read_text().splitlines():
                r=json.loads(line);rows[r['step']]=r
    rows=[rows[k] for k in sorted(rows)]
    for ax,key in zip(axs,['train','test1000']):
        ax.plot([r['step'] for r in rows],[r[key]['bit_accuracy'] for r in rows],'.-',label=label,markersize=3)
    complete=json.loads((folder/'summary.json').read_text())
    summary.append(dict(label=label,summary=complete))
for ax,title in zip(axs,['Training: exhaustive 256 length-8 strings','Monitoring: 1,000 fixed length-1,000 strings']):
    ax.set(title=title,xlabel='Optimizer updates (2 per epoch)',ylabel='Bit accuracy',xlim=(0,1000),ylim=(.4,1.02))
    ax.legend(fontsize=8);ax.grid(alpha=.15)
fig.suptitle('Rule-30: shared recurrent logic vs MLP blocks\n99,992 vs 100,000 parameters; Adam 1e-4; MSE; batch 128')
fig.savefig(root/'comparison.png',dpi=180);fig.savefig(root/'comparison.pdf')
(root/'summary.json').write_text(json.dumps(summary,indent=2))
for entry in summary:
    s=entry['summary']
    print(entry['label'],s.get('fine_first_sustained_perfect',dict(train=s.get('first_perfect_train_step'),test1000=s.get('first_perfect_fixed_long_step'))))
