"""Plot the logic screen alongside the fixed published MLP control."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path('runs/logic_grokking_control')
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
    for ax, directory in zip(axes.flat, sorted(root.glob('run_*'))):
        config = json.loads((directory/'config.json').read_text())
        rows = [json.loads(s) for s in (directory/'metrics.jsonl').read_text().splitlines()]
        for subset, color in [('train','#2563eb'),('heldout','#e66c24')]:
            ax.plot([r['step'] for r in rows], [100*r[subset+'_accuracy'] for r in rows], color=color, label='Logic '+subset)
        mode = 'grokking' if config['wd']==.03 else 'comprehension'
        baseline = [json.loads(s) for s in (Path('runs/mlp_grokking_control')/mode/'metrics.jsonl').read_text().splitlines()]
        ax.plot([r['step'] for r in baseline], [100*r['heldout_accuracy'] for r in baseline], color='#666666', ls='--', alpha=.6, label='MLP heldout')
        ax.set_title(f"init ±{config['scale']}, lr {config['lr']}, wd {config['wd']}", fontsize=10)
        ax.set_ylim(-2,102)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel('Optimizer updates')
    fig.supylabel('Accuracy (%)')
    fig.suptitle('Logic learnability screen — same modulo-53 split; bounded learned embeddings\nSolid curves stop at latest recorded update; dashed curves are completed MLP controls')
    fig.tight_layout()
    fig.savefig(root/'curves.png',dpi=160)
    fig.savefig(root/'curves.pdf')


if __name__ == '__main__':
    main()
